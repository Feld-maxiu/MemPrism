#!/usr/bin/env python3
"""Create ALFRED-only partial teacher-prior de-calibration checkpoints."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import torch


MEMCOMPILER_ROOT = Path(__file__).resolve().parents[1]
for path in (MEMCOMPILER_ROOT / "scripts", MEMCOMPILER_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from train_grpo_planner_eb_alfred import build_model  # noqa: E402


MODEL_BIAS_KEY = "planner.head_action.bias"
PLANNER_BIAS_KEY = "head_action.bias"
FEATURE_KEYS = ("obs_embed", "goal_embed", "window_summary", "global_stats")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Restore a controlled fraction of the ALFRED teacher action prior "
            "to an alpha=1 uniform-prior calibrated checkpoint."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--distill-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.5])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--min-effective-actions", type=float, default=10.0)
    parser.add_argument("--max-effective-actions", type=float, default=100.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_torch(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_records(path: Path) -> List[Mapping[str, Any]]:
    payload = load_torch(path)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping):
        for key in ("distill_records", "teacher_records", "records", "data"):
            records = payload.get(key)
            if isinstance(records, list):
                return records
    raise ValueError(f"No distillation record list found in {path}")


def normalized_teacher_mean(
    records: Sequence[Mapping[str, Any]], eps: float
) -> torch.Tensor:
    distributions: List[torch.Tensor] = []
    for index, record in enumerate(records):
        if "q_T" not in record:
            raise KeyError(f"Record {index} has no q_T teacher distribution")
        values = torch.as_tensor(record["q_T"], dtype=torch.float64).flatten()
        if values.numel() != 144:
            raise ValueError(f"Record {index} q_T has {values.numel()} values, expected 144")
        total = values.sum()
        if not torch.isfinite(values).all() or float(total.item()) <= 0.0:
            raise ValueError(f"Record {index} contains an invalid q_T distribution")
        distributions.append(values / total)
    if not distributions:
        raise ValueError("Distillation data contains no records")
    mean = torch.stack(distributions).mean(dim=0)
    return mean.clamp_min(eps) / mean.clamp_min(eps).sum()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def alpha_label(alpha: float) -> str:
    text = f"{alpha:g}".replace("-", "m").replace(".", "p")
    return f"alpha_{text}"


def effective_action_metrics(logits: torch.Tensor) -> Dict[str, float]:
    probabilities = torch.softmax(logits.to(torch.float64), dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-30).log()).sum(dim=-1)
    mean_probabilities = probabilities.mean(dim=0)
    mean_entropy = -(
        mean_probabilities * mean_probabilities.clamp_min(1e-30).log()
    ).sum()
    indices = logits.argmax(dim=-1)
    counts = torch.bincount(indices, minlength=logits.shape[-1]).to(torch.float64)
    empirical = counts / counts.sum().clamp_min(1.0)
    nonzero = empirical[empirical > 0]
    empirical_entropy = -(nonzero * nonzero.log()).sum()
    top = empirical.topk(2).values
    return {
        "state_entropy": float(entropy.mean().item()),
        "state_effective_actions": float(math.exp(float(entropy.mean().item()))),
        "mean_distribution_entropy": float(mean_entropy.item()),
        "mean_distribution_effective_actions": float(math.exp(float(mean_entropy.item()))),
        "argmax_unique_actions": float((counts > 0).sum().item()),
        "argmax_effective_actions": float(math.exp(float(empirical_entropy.item()))),
        "argmax_top1_share": float(top[0].item()),
        "argmax_top2_share": float(top.sum().item()),
    }


def policy_logits(
    checkpoint: Path,
    records: Sequence[Mapping[str, Any]],
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    model = build_model(checkpoint, device)
    model.eval()
    outputs: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(records), max(1, batch_size)):
            chunk = records[start : start + max(1, batch_size)]
            batch = {
                key: torch.stack(
                    [torch.as_tensor(record[key]).to(torch.float32) for record in chunk]
                ).to(device)
                for key in FEATURE_KEYS
            }
            outputs.append(model(batch).to(torch.float32).cpu())
    return torch.cat(outputs, dim=0)


def update_biases(checkpoint: Dict[str, Any], correction: torch.Tensor) -> None:
    updated = 0
    model_state = checkpoint.get("model_state_dict")
    if isinstance(model_state, Mapping) and MODEL_BIAS_KEY in model_state:
        bias = model_state[MODEL_BIAS_KEY]
        model_state[MODEL_BIAS_KEY] = bias + correction.to(bias.dtype)
        updated += 1
    planner_state = checkpoint.get("planner_state_dict")
    if isinstance(planner_state, Mapping) and PLANNER_BIAS_KEY in planner_state:
        bias = planner_state[PLANNER_BIAS_KEY]
        planner_state[PLANNER_BIAS_KEY] = bias + correction.to(bias.dtype)
        updated += 1
    if updated == 0:
        raise KeyError(
            f"Checkpoint contains neither {MODEL_BIAS_KEY!r} nor {PLANNER_BIAS_KEY!r}"
        )


def main() -> int:
    args = parse_args()
    args.source_checkpoint = args.source_checkpoint.expanduser().resolve()
    args.distill_data = args.distill_data.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    for path in (args.source_checkpoint, args.distill_data):
        if not path.is_file():
            raise FileNotFoundError(path)
    if any(not 0.0 <= alpha <= 1.0 for alpha in args.alphas):
        raise ValueError("Every alpha must be in [0, 1]")

    records = load_records(args.distill_data)
    teacher_mean = normalized_teacher_mean(records, args.eps)
    log_prior = teacher_mean.log()
    centered_log_prior = log_prior - log_prior.mean()
    source_logits = policy_logits(
        args.source_checkpoint,
        records,
        torch.device(args.device),
        args.batch_size,
    )
    source_checkpoint = load_torch(args.source_checkpoint)
    if not isinstance(source_checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint format: {args.source_checkpoint}")

    provenance = {
        "type": "alfred_teacher_prior_partial_decalibration",
        "source_checkpoint": str(args.source_checkpoint),
        "source_checkpoint_sha256": file_sha256(args.source_checkpoint),
        "distill_data": str(args.distill_data),
        "distill_data_sha256": file_sha256(args.distill_data),
        "records": len(records),
        "formula": "bias += (1 - alpha) * centered(log(mean(normalize(q_T))))",
        "eps": args.eps,
        "source_posthoc_calibration": source_checkpoint.get("posthoc_calibration"),
    }
    summaries: List[Dict[str, Any]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for alpha in args.alphas:
        correction = (1.0 - float(alpha)) * centered_log_prior
        output_path = args.output_dir / alpha_label(alpha) / "final.pt"
        if output_path.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {output_path}; pass --overwrite")
        candidate = copy.deepcopy(source_checkpoint)
        update_biases(candidate, correction)
        correction_sha = hashlib.sha256(
            correction.to(torch.float64).numpy().tobytes()
        ).hexdigest()
        candidate_calibration = {
            **provenance,
            "alpha": float(alpha),
            "correction_sha256": correction_sha,
            "correction_min": float(correction.min().item()),
            "correction_max": float(correction.max().item()),
            "correction_std": float(correction.std().item()),
        }
        candidate["posthoc_calibration"] = candidate_calibration
        config = dict(candidate.get("config", {}) or {})
        config["alfred_teacher_prior_decalibration_alpha"] = float(alpha)
        candidate["config"] = config
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(candidate, output_path)

        metrics = effective_action_metrics(source_logits + correction.to(source_logits.dtype))
        eligible = (
            args.min_effective_actions
            <= metrics["state_effective_actions"]
            <= args.max_effective_actions
        )
        summaries.append(
            {
                "alpha": float(alpha),
                "checkpoint": str(output_path),
                "eligible": bool(eligible),
                **metrics,
            }
        )

    summary = {
        "provenance": provenance,
        "eligibility_range": [args.min_effective_actions, args.max_effective_actions],
        "source_metrics": effective_action_metrics(source_logits),
        "candidates": summaries,
    }
    summary_path = args.output_dir / "calibration_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
