"""Train the MemPrism view planner with optional DDP and wandb logging.

The script consumes offline records produced by Step B and Step C:

Distillation records may contain either precomputed ``z_t`` or encoder inputs:
``obs_embed``, ``goal_embed``, ``window_summary``, ``global_stats``.
Each record must also contain a dense ``q_T`` distribution over the 144 view
actions, or a sparse teacher distribution that can be normalized.

DPO records must contain ``a_plus`` and ``a_minus`` plus the same feature mode
as the distillation records. If only ``z_t`` is present, the script trains the
planner head only. If encoder inputs are present, gradients flow through both
Enc and pi_view.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler, random_split

try:
    from torch.amp import GradScaler as _TorchGradScaler

    def make_grad_scaler(enabled: bool) -> Any:
        return _TorchGradScaler("cuda", enabled=enabled)

except ImportError:
    from torch.cuda.amp import GradScaler as _TorchGradScaler

    def make_grad_scaler(enabled: bool) -> Any:
        return _TorchGradScaler(enabled=enabled)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.view_compiler.view_types import (  # noqa: E402
    ALL_VIEW_ACTIONS,
    CHECKPOINT_SCHEMA_VERSION,
    VIEW_ACTION_SCHEMA_VERSION,
    ViewAction,
    get_action_space_fingerprint,
    validate_action_space_metadata,
    view_action_from_dict,
)
from agent_system.view_planner.encoder import (  # noqa: E402
    DEFAULT_MINILM_MODEL_NAME,
    GLOBAL_STATS_KEYS,
    WINDOW_SUMMARY_CHANNELS,
    ViewEncoder,
)
from agent_system.view_planner.planner import ViewPlanner  # noqa: E402
from agent_system.view_planner.training.joint_trainer import (  # noqa: E402
    action_index_to_axes,
    action_index_to_factors,
)
from agent_system.view_planner.training.teacher import (  # noqa: E402
    normalize_teacher_distribution,
    teacher_distribution_to_dense,
)
from scripts.train_eval_selection import d1_effective_val_ratio, select_d1_eval_loaders  # noqa: E402

ENCODER_KEYS = ("obs_embed", "goal_embed", "window_summary", "global_stats")
FEATURE_MODES = ("auto", "encoder", "z")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MemPrism Enc + pi_view with D1 distillation and D2 DPO.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--distill-data", type=Path, default=None)
    parser.add_argument("--dpo-data", type=Path, default=None)
    parser.add_argument(
        "--reference-path",
        type=Path,
        default=None,
        help="Optional ALFWorld reference trajectory JSONL. Used for provenance and data sanity summaries only.",
    )
    parser.add_argument("--stage", choices=["d1", "d2", "both"], default="both")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/memprism_router"))
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--feature-mode", choices=FEATURE_MODES, default="auto")
    parser.add_argument("--smoke-test", action="store_true", help="Run the training loop on synthetic in-memory data.")
    parser.add_argument("--dry-run", action="store_true", help="Load and summarize data, then exit before training.")

    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--obs-dim", type=int, default=384)
    parser.add_argument("--goal-dim", type=int, default=384)
    parser.add_argument("--text-model-name", default=DEFAULT_MINILM_MODEL_NAME)
    parser.add_argument(
        "--window-summary-channel",
        choices=WINDOW_SUMMARY_CHANNELS,
        default=os.environ.get("MEMPRISM_WINDOW_SUMMARY_CHANNEL", "legacy"),
        help="Feature contract used when the precomputed window summary was built.",
    )
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--d-feedforward", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--d1-epochs", type=int, default=3)
    parser.add_argument("--d2-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dpo-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dpo-lr", type=float, default=5e-6)
    parser.add_argument("--lr-schedule", choices=["none", "cosine"], default="none")
    parser.add_argument("--min-lr-ratio", type=float, default=0.01,
                        help="Minimum LR as ratio of initial LR for cosine schedule (default: 0.01)")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lambda-cost", type=float, default=0.02)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=0.02)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--eval-on-train", action="store_true", help="Evaluate on the full training split when no validation split is used.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-distill-records", type=int, default=None)
    parser.add_argument("--max-dpo-records", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")

    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "memprism-view"))
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--wandb-run-name", default=os.environ.get("WANDB_NAME"))
    parser.add_argument("--wandb-mode", default=os.environ.get("WANDB_MODE", "online"))
    parser.add_argument("--wandb-tags", nargs="*", default=[])
    return parser.parse_args()


def setup_distributed() -> Tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    return distributed, rank, local_rank, world_size


def cleanup_distributed(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def is_rank0(rank: int) -> bool:
    return rank == 0


def seed_everything(seed: int, rank: int = 0) -> None:
    seed = int(seed) + int(rank)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_torch(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_records(path: Path, preferred_keys: Sequence[str]) -> List[Any]:
    suffix = path.suffix.lower()
    if suffix in {".pt", ".pth"}:
        obj = load_torch(path)
    elif suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            obj = [json.loads(line) for line in f if line.strip()]
    elif suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
    else:
        raise ValueError(f"Unsupported record file extension: {path}")

    if isinstance(obj, Mapping):
        for key in preferred_keys:
            if key in obj:
                obj = obj[key]
                break
        else:
            for key in ("records", "data"):
                if key in obj:
                    obj = obj[key]
                    break

    if not isinstance(obj, Sequence) or isinstance(obj, (str, bytes, bytearray)):
        raise ValueError(f"{path} must contain a sequence of records")
    return list(obj)


def record_get(record: Any, key: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(key, default)
    return getattr(record, key, default)


def has_record_key(record: Any, key: str) -> bool:
    sentinel = object()
    return record_get(record, key, sentinel) is not sentinel


def as_1d_tensor(value: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if torch.is_tensor(value):
        tensor = value.detach().to(dtype=dtype)
    else:
        tensor = torch.tensor(value, dtype=dtype)
    while tensor.dim() > 1 and tensor.shape[0] == 1:
        tensor = tensor.squeeze(0)
    return tensor


def dense_teacher_distribution(record: Any) -> torch.Tensor:
    q_t = record_get(record, "q_T")
    if q_t is None:
        q_t = record_get(record, "teacher_distribution")
    if q_t is None:
        q_t = record_get(record, "teacher_dist")
    if q_t is None:
        raise ValueError("Distillation record must contain q_T or teacher_distribution")

    if torch.is_tensor(q_t) or (
        isinstance(q_t, Sequence)
        and not isinstance(q_t, (str, bytes, bytearray))
        and len(q_t) == len(ALL_VIEW_ACTIONS)
        and all(isinstance(x, (int, float)) for x in q_t)
    ):
        q = as_1d_tensor(q_t)
    else:
        q = torch.tensor(
            teacher_distribution_to_dense(normalize_teacher_distribution(q_t)),
            dtype=torch.float32,
        )
    if q.numel() != len(ALL_VIEW_ACTIONS):
        raise ValueError(f"q_T must have {len(ALL_VIEW_ACTIONS)} entries, got {q.numel()}")
    return q / q.sum().clamp_min(1e-8)


def action_to_index(action: Any) -> int:
    if isinstance(action, int):
        return int(action)
    if torch.is_tensor(action):
        return int(action.item())
    if isinstance(action, ViewAction):
        return int(action.action_index)
    if isinstance(action, Mapping):
        if "a_view" in action:
            return action_to_index(action["a_view"])
        return int(view_action_from_dict(action).action_index)
    raise TypeError(f"Unsupported view action: {action!r}")


def teacher_top_index(record: Any, q_t: torch.Tensor) -> int:
    top = record_get(record, "teacher_top_actions")
    if top:
        return action_to_index(top[0])
    top = record_get(record, "teacher_top_action")
    if top is not None:
        return action_to_index(top)
    top = record_get(record, "teacher_top_index")
    if top is not None:
        return action_to_index(top)
    return int(q_t.argmax().item())


def choose_feature_mode(records: Sequence[Any], requested: str) -> str:
    if not records:
        raise ValueError("Empty dataset")
    all_encoder = all(all(has_record_key(record, key) for key in ENCODER_KEYS) for record in records)
    all_z = all(has_record_key(record, "z_t") for record in records)
    if requested == "encoder":
        if not all_encoder:
            raise ValueError("feature-mode=encoder requires obs_embed/goal_embed/window_summary/global_stats in every record")
        return "encoder"
    if requested == "z":
        if not all_z:
            raise ValueError("feature-mode=z requires z_t in every record")
        return "z"
    if all_encoder:
        return "encoder"
    if all_z:
        return "z"
    raise ValueError("Records must all contain encoder inputs or all contain z_t")


class DistillationRecordDataset(Dataset):
    def __init__(self, records: Sequence[Any], feature_mode: str = "auto"):
        self.records = list(records)
        self.feature_mode = choose_feature_mode(self.records, feature_mode)

    def __len__(self) -> int:
        return len(self.records)

    def _features(self, record: Any) -> Dict[str, torch.Tensor]:
        if self.feature_mode == "encoder":
            return {
                "obs_embed": as_1d_tensor(record_get(record, "obs_embed")),
                "goal_embed": as_1d_tensor(record_get(record, "goal_embed")),
                "window_summary": as_1d_tensor(record_get(record, "window_summary")),
                "global_stats": as_1d_tensor(record_get(record, "global_stats")),
            }
        return {"z_t": as_1d_tensor(record_get(record, "z_t"))}

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        record = self.records[idx]
        q_t = dense_teacher_distribution(record)
        action_costs = record_get(record, "action_costs")
        if action_costs is None:
            action_costs = torch.zeros(len(ALL_VIEW_ACTIONS), dtype=torch.float32)
        else:
            action_costs = as_1d_tensor(action_costs)
        if action_costs.numel() != len(ALL_VIEW_ACTIONS):
            raise ValueError(f"action_costs must have {len(ALL_VIEW_ACTIONS)} entries, got {action_costs.numel()}")

        item = self._features(record)
        item.update({
            "q_T": q_t,
            "action_costs": action_costs,
            "teacher_top_idx": torch.tensor(teacher_top_index(record, q_t), dtype=torch.long),
        })
        return item


class DPORecordDataset(Dataset):
    def __init__(self, records: Sequence[Any], feature_mode: str = "auto"):
        self.records = list(records)
        self.feature_mode = choose_feature_mode(self.records, feature_mode)

    def __len__(self) -> int:
        return len(self.records)

    def _features(self, record: Any) -> Dict[str, torch.Tensor]:
        if self.feature_mode == "encoder":
            return {
                "obs_embed": as_1d_tensor(record_get(record, "obs_embed")),
                "goal_embed": as_1d_tensor(record_get(record, "goal_embed")),
                "window_summary": as_1d_tensor(record_get(record, "window_summary")),
                "global_stats": as_1d_tensor(record_get(record, "global_stats")),
            }
        return {"z_t": as_1d_tensor(record_get(record, "z_t"))}

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        record = self.records[idx]
        item = self._features(record)
        item.update({
            "a_plus": torch.tensor(action_to_index(record_get(record, "a_plus")), dtype=torch.long),
            "a_minus": torch.tensor(action_to_index(record_get(record, "a_minus")), dtype=torch.long),
        })
        return item


class ViewPolicyModel(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        obs_dim: int = 384,
        goal_dim: int = 384,
        n_heads: int = 4,
        n_layers: int = 3,
        d_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = ViewEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_feedforward=d_feedforward,
            dropout=dropout,
            obs_dim=obs_dim,
            goal_dim=goal_dim,
        )
        self.planner = ViewPlanner(d_model=d_model, dropout=dropout)
        # The current 144-way objective trains the joint action head only.
        # ``entity_hint_head`` is kept for legacy render-stage hints, but it is not
        # part of D1/D2 losses; freeze it so DDP does not wait for unused grads.
        for param in self.planner.entity_hint_head.parameters():
            param.requires_grad = False

    def encode(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if all(key in batch for key in ENCODER_KEYS):
            return self.encoder(
                batch["obs_embed"],
                batch["goal_embed"],
                batch["window_summary"],
                batch["global_stats"],
            )
        if "z_t" not in batch:
            raise KeyError("Batch must contain encoder inputs or z_t")
        return batch["z_t"]

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.planner.forward_joint_logits(self.encode(batch))


def move_batch(batch: Mapping[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def amp_context(device: torch.device, amp: str):
    if amp == "none" or device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def distill_loss(
    logits: torch.Tensor,
    q_t: torch.Tensor,
    action_costs: torch.Tensor,
    teacher_top_idx: torch.Tensor,
    lambda_cost: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    q_t = q_t / q_t.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    kl = (q_t * (q_t.clamp_min(1e-8).log() - log_probs)).sum(dim=-1).mean()
    expected_cost = (probs * action_costs).sum(dim=-1).mean()
    loss = kl + lambda_cost * expected_cost

    with torch.no_grad():
        pred_idx = probs.argmax(dim=-1)
        pred_tau, pred_sigma, pred_gamma = action_index_to_axes(pred_idx)
        top_tau, top_sigma, top_gamma = action_index_to_axes(teacher_top_idx)

    return loss, {
        "loss": float(loss.detach().item()),
        "distillation_kl": float(kl.detach().item()),
        "expected_cost": float(expected_cost.detach().item()),
        "view_type_accuracy": float((pred_tau == top_tau).float().mean().item()),
        "scope_accuracy": float((pred_sigma == top_sigma).float().mean().item()),
        "granularity_accuracy": float((pred_gamma == top_gamma).float().mean().item()),
    }


def dpo_loss(
    model: nn.Module,
    ref_model: nn.Module,
    batch: Mapping[str, torch.Tensor],
    beta: float,
    alpha: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    theta_log_probs = F.log_softmax(model(batch), dim=-1)
    plus_idx = batch["a_plus"]
    minus_idx = batch["a_minus"]
    logp_theta_plus = theta_log_probs.gather(-1, plus_idx.view(-1, 1)).squeeze(-1)
    logp_theta_minus = theta_log_probs.gather(-1, minus_idx.view(-1, 1)).squeeze(-1)

    with torch.no_grad():
        ref_log_probs = F.log_softmax(ref_model(batch), dim=-1)
        logp_ref_plus = ref_log_probs.gather(-1, plus_idx.view(-1, 1)).squeeze(-1)
        logp_ref_minus = ref_log_probs.gather(-1, minus_idx.view(-1, 1)).squeeze(-1)

    delta = (logp_theta_plus - logp_ref_plus) - (logp_theta_minus - logp_ref_minus)
    raw_dpo = -F.logsigmoid(beta * delta).mean()
    ref_probs = ref_log_probs.exp()
    kl_to_ref = (ref_probs * (ref_log_probs - theta_log_probs)).sum(dim=-1).mean()
    loss = raw_dpo + alpha * kl_to_ref

    with torch.no_grad():
        pred_idx = theta_log_probs.argmax(dim=-1)
        plus_tau, plus_sigma, plus_gamma = action_index_to_axes(plus_idx)
        pred_tau, pred_sigma, pred_gamma = action_index_to_axes(pred_idx)

    return loss, {
        "total_loss": float(loss.detach().item()),
        "dpo_loss": float(raw_dpo.detach().item()),
        "kl_to_ref": float(kl_to_ref.detach().item()),
        "logp_pref_mean": float(logp_theta_plus.detach().mean().item()),
        "logp_dispr_mean": float(logp_theta_minus.detach().mean().item()),
        "pref_acc_tau": float((pred_tau == plus_tau).float().mean().item()),
        "pref_acc_sigma": float((pred_sigma == plus_sigma).float().mean().item()),
        "pref_acc_gamma": float((pred_gamma == plus_gamma).float().mean().item()),
    }


class MetricAccumulator:
    def __init__(self) -> None:
        self.totals: Dict[str, float] = {}
        self.count = 0

    def update(self, metrics: Mapping[str, float], n: int) -> None:
        self.count += int(n)
        for key, value in metrics.items():
            self.totals[key] = self.totals.get(key, 0.0) + float(value) * int(n)

    def compute(self) -> Dict[str, float]:
        if self.count <= 0:
            return {}
        return {key: value / self.count for key, value in self.totals.items()}

    def reduce(self, device: torch.device) -> Dict[str, float]:
        if not dist.is_available() or not dist.is_initialized():
            return self.compute()
        keys = sorted(self.totals)
        values = [self.totals[key] for key in keys] + [float(self.count)]
        tensor = torch.tensor(values, dtype=torch.float64, device=device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        count = max(float(tensor[-1].item()), 1.0)
        return {key: float(tensor[i].item() / count) for i, key in enumerate(keys)}


def make_loader(
    dataset: Dataset,
    batch_size: int,
    distributed: bool,
    shuffle: bool,
    num_workers: int,
) -> Tuple[DataLoader, Optional[DistributedSampler]]:
    sampler = DistributedSampler(dataset, shuffle=shuffle, drop_last=False) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    return loader, sampler


def split_train_val(dataset: Dataset, val_ratio: float, seed: int) -> Tuple[Dataset, Optional[Dataset]]:
    if val_ratio <= 0.0 or len(dataset) < 2:
        return dataset, None
    val_size = int(round(len(dataset) * val_ratio))
    val_size = min(max(val_size, 1), len(dataset) - 1)
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_size, val_size], generator=generator)


def make_scheduler(optimizer: torch.optim.Optimizer, args: argparse.Namespace, total_steps: int) -> Optional[Any]:
    if args.lr_schedule == "none":
        return None
    if args.lr_schedule == "cosine":
        from torch.optim.lr_scheduler import CosineAnnealingLR
        return CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * args.min_lr_ratio)
    raise ValueError(f"Unknown lr_schedule: {args.lr_schedule}")


def train_d1_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    args: argparse.Namespace,
    logger: Any,
    global_step: int,
    rank: int,
) -> Tuple[Dict[str, float], int]:
    model.train()
    accum = MetricAccumulator()
    for step, batch in enumerate(loader, start=1):
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with amp_context(device, args.amp):
            loss, metrics = distill_loss(
                model(batch),
                batch["q_T"],
                batch["action_costs"],
                batch["teacher_top_idx"],
                args.lambda_cost,
            )
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()

        global_step += 1
        accum.update(metrics, n=batch["q_T"].shape[0])
        if is_rank0(rank) and logger is not None and global_step % args.log_every == 0:
            logger.log({f"d1/train_step/{key}": value for key, value in metrics.items()}, step=global_step)
    return accum.reduce(device), global_step


def evaluate_d1(model: nn.Module, loader: Optional[DataLoader], device: torch.device, args: argparse.Namespace) -> Dict[str, float]:
    if loader is None:
        return {}
    model.eval()
    accum = MetricAccumulator()
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            _, metrics = distill_loss(
                model(batch),
                batch["q_T"],
                batch["action_costs"],
                batch["teacher_top_idx"],
                args.lambda_cost,
            )
            accum.update(metrics, n=batch["q_T"].shape[0])
    return accum.reduce(device)


def train_d2_epoch(
    model: nn.Module,
    ref_model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    args: argparse.Namespace,
    logger: Any,
    global_step: int,
    rank: int,
) -> Tuple[Dict[str, float], int]:
    model.train()
    ref_model.eval()
    accum = MetricAccumulator()
    for batch in loader:
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with amp_context(device, args.amp):
            loss, metrics = dpo_loss(model, ref_model, batch, beta=args.beta, alpha=args.alpha)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
        global_step += 1
        accum.update(metrics, n=batch["a_plus"].shape[0])
        if is_rank0(rank) and logger is not None and global_step % args.log_every == 0:
            logger.log({f"d2/train_step/{key}": value for key, value in metrics.items()}, step=global_step)
    return accum.reduce(device), global_step


def evaluate_d2(
    model: nn.Module,
    ref_model: nn.Module,
    loader: Optional[DataLoader],
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, float]:
    if loader is None:
        return {}
    model.eval()
    ref_model.eval()
    accum = MetricAccumulator()
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            _, metrics = dpo_loss(model, ref_model, batch, beta=args.beta, alpha=args.alpha)
            accum.update(metrics, n=batch["a_plus"].shape[0])
    return accum.reduce(device)


def selected_axis_distribution(
    model: nn.Module,
    loader: Optional[DataLoader],
    device: torch.device,
    max_batches: int = 64,
) -> Dict[str, float]:
    if loader is None:
        return {}
    model.eval()
    relation_counts = torch.zeros(4, dtype=torch.float64, device=device)
    window_counts = torch.zeros(3, dtype=torch.float64, device=device)
    outcome_counts = torch.zeros(4, dtype=torch.float64, device=device)
    granularity_counts = torch.zeros(3, dtype=torch.float64, device=device)
    sigma_counts = torch.zeros(12, dtype=torch.float64, device=device)
    total = torch.zeros(1, dtype=torch.float64, device=device)
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            batch = move_batch(batch, device)
            idx = model(batch).argmax(dim=-1)
            relation, window, outcome, granularity = action_index_to_factors(idx)
            _, sigma, _ = action_index_to_axes(idx)
            relation_counts += torch.bincount(relation, minlength=4).to(device=device, dtype=torch.float64)
            window_counts += torch.bincount(window, minlength=3).to(device=device, dtype=torch.float64)
            outcome_counts += torch.bincount(outcome, minlength=4).to(device=device, dtype=torch.float64)
            granularity_counts += torch.bincount(granularity, minlength=3).to(device=device, dtype=torch.float64)
            sigma_counts += torch.bincount(sigma, minlength=12).to(device=device, dtype=torch.float64)
            total += idx.numel()

    count_tensors = (
        relation_counts,
        window_counts,
        outcome_counts,
        granularity_counts,
        sigma_counts,
        total,
    )
    if dist.is_available() and dist.is_initialized():
        for tensor in count_tensors:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    denom = max(float(total.item()), 1.0)
    metrics: Dict[str, float] = {}
    canonical = (
        ("relation", relation_counts),
        ("window", window_counts),
        ("outcome", outcome_counts),
        ("granularity", granularity_counts),
    )
    for name, counts in canonical:
        for i, value in enumerate((counts / denom).tolist()):
            metrics[f"selected_{name}/{i}"] = float(value)

    # Existing dashboards keep their historical keys.
    for i, value in enumerate((relation_counts / denom).tolist()):
        metrics[f"selected_tau/{i}"] = float(value)
    for i, value in enumerate((sigma_counts / denom).tolist()):
        metrics[f"selected_sigma/{i}"] = float(value)
    for i, value in enumerate((granularity_counts / denom).tolist()):
        metrics[f"selected_gamma/{i}"] = float(value)
    return metrics


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    args: argparse.Namespace,
    stage: str,
    epoch: int,
    metrics: Mapping[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    module = unwrap_model(model)
    checkpoint = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "method_name": "MemPrism",
        "view_action_schema_version": VIEW_ACTION_SCHEMA_VERSION,
        "view_action_space_fingerprint": get_action_space_fingerprint(),
        "window_summary_channel": getattr(
            args,
            "window_summary_channel",
            getattr(args, "planner_window_summary_channel", None),
        ),
        "model_state_dict": module.state_dict(),
        "encoder_state_dict": module.encoder.state_dict(),
        "planner_state_dict": module.planner.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "stage": stage,
        "epoch": epoch,
        "metrics": dict(metrics),
        "config": vars(args),
    }
    torch.save(checkpoint, path)


def load_checkpoint(path: Path, model: nn.Module) -> None:
    checkpoint = load_torch(path)
    validate_action_space_metadata(checkpoint, source=str(path))
    module = unwrap_model(model)
    if "model_state_dict" in checkpoint:
        module.load_state_dict(checkpoint["model_state_dict"], strict=False)
    else:
        if "encoder_state_dict" in checkpoint:
            module.encoder.load_state_dict(checkpoint["encoder_state_dict"], strict=False)
        if "planner_state_dict" in checkpoint:
            module.planner.load_state_dict(checkpoint["planner_state_dict"], strict=False)


class WandbLogger:
    def __init__(self, args: argparse.Namespace, rank: int):
        self.run = None
        if not args.wandb or not is_rank0(rank):
            return
        import wandb

        self.run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            mode=args.wandb_mode,
            tags=args.wandb_tags,
            config=vars(args),
        )

    def log(self, metrics: Mapping[str, float], step: Optional[int] = None) -> None:
        if self.run is not None:
            self.run.log(dict(metrics), step=step)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()


def summarize_dpo_records(records: Sequence[Any]) -> Dict[str, float]:
    pair_types = Counter(str(record_get(record, "pair_type", "unknown")) for record in records)
    metrics: Dict[str, float] = {f"data/pair_type/{key}": float(value) for key, value in pair_types.items()}
    margins: List[float] = []
    amr_gaps: List[float] = []
    cost_gaps: List[float] = []
    for record in records:
        metadata = record_get(record, "metadata", {}) or {}
        if not isinstance(metadata, Mapping):
            continue
        if "score_plus" in metadata and "score_minus" in metadata:
            margins.append(float(metadata["score_plus"]) - float(metadata["score_minus"]))
        if "AMR_plus" in metadata and "AMR_minus" in metadata:
            amr_gaps.append(float(metadata["AMR_plus"]) - float(metadata["AMR_minus"]))
        if "cost_plus" in metadata and "cost_minus" in metadata:
            cost_gaps.append(float(metadata["cost_plus"]) - float(metadata["cost_minus"]))
    if margins:
        metrics["data/dpo_score_margin_mean"] = sum(margins) / len(margins)
    if amr_gaps:
        metrics["data/dpo_amr_gap_mean"] = sum(amr_gaps) / len(amr_gaps)
    if cost_gaps:
        metrics["data/dpo_cost_gap_mean"] = sum(cost_gaps) / len(cost_gaps)
    return metrics


def synthetic_records(
    n: int = 64,
    d_model: int = 256,
    obs_dim: int = 384,
    goal_dim: int = 384,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    distill_records: List[Dict[str, Any]] = []
    dpo_records: List[Dict[str, Any]] = []
    for i in range(n):
        top = i % len(ALL_VIEW_ACTIONS)
        neg = (top + 17) % len(ALL_VIEW_ACTIONS)
        q = torch.full((len(ALL_VIEW_ACTIONS),), 1e-4, dtype=torch.float32)
        q[top] = 0.85
        q[(top + 1) % len(ALL_VIEW_ACTIONS)] = 0.1
        q[(top + 2) % len(ALL_VIEW_ACTIONS)] = 0.05
        q = q / q.sum()
        action_costs = torch.linspace(0.0, 1.0, len(ALL_VIEW_ACTIONS))
        features = {
            "obs_embed": torch.randn(obs_dim),
            "goal_embed": torch.randn(goal_dim),
            "window_summary": torch.randn(128),
            "global_stats": torch.randn(len(GLOBAL_STATS_KEYS)),
        }
        distill_records.append({
            **features,
            "q_T": q,
            "action_costs": action_costs,
            "teacher_top_index": top,
        })
        dpo_records.append({
            **features,
            "a_plus": top,
            "a_minus": neg,
            "pair_type": "synthetic",
            "metadata": {
                "AMR_plus": 1.0,
                "AMR_minus": 0.0,
                "score_plus": 0.95,
                "score_minus": 0.0,
                "cost_plus": 0.1,
                "cost_minus": 0.3,
            },
        })
    return distill_records, dpo_records


def require_data(args: argparse.Namespace) -> None:
    if args.smoke_test:
        return
    if args.stage in {"d1", "both"} and args.distill_data is None:
        raise ValueError("--distill-data is required for stage d1/both")
    if args.stage in {"d2", "both"} and args.dpo_data is None:
        raise ValueError("--dpo-data is required for stage d2/both")


def maybe_limit(records: List[Any], limit: Optional[int]) -> List[Any]:
    if limit is None or limit <= 0:
        return records
    return records[:limit]


def summarize_reference_path(path: Optional[Path]) -> Dict[str, float]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"--reference-path does not exist: {path}")

    trajectories = 0
    steps = 0
    won = 0
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            trajectories += 1
            record = json.loads(line)
            traj_steps = record.get("steps") or []
            if isinstance(traj_steps, list):
                steps += len(traj_steps)
            won += int(bool(record.get("won", False)))

    return {
        "reference/trajectories": float(trajectories),
        "reference/decision_steps": float(steps),
        "reference/won": float(won),
        "reference/success_rate": float(won / trajectories) if trajectories else 0.0,
    }


def resolve_run_feature_mode(
    args: argparse.Namespace,
    distill_records: Sequence[Any],
    dpo_records: Sequence[Any],
) -> str:
    modes: List[str] = []
    if args.stage in {"d1", "both"}:
        modes.append(choose_feature_mode(distill_records, args.feature_mode))
    if args.stage in {"d2", "both"}:
        modes.append(choose_feature_mode(dpo_records, args.feature_mode))
    if not modes:
        return "encoder"
    first = modes[0]
    if any(mode != first for mode in modes):
        raise ValueError(
            f"D1 and D2 data use different feature modes: {modes}. "
            "Use consistent encoder inputs or consistent z_t records."
        )
    return first


def freeze_z_mode_unused_modules(model: ViewPolicyModel, feature_mode: str) -> None:
    if feature_mode == "z":
        for param in model.encoder.parameters():
            param.requires_grad = False


def main() -> None:
    args = parse_args()
    require_data(args)
    distributed, rank, local_rank, world_size = setup_distributed()
    seed_everything(args.seed, rank)

    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
        args.amp = "none"
    use_fp16_scaler = args.amp == "fp16" and device.type == "cuda"

    logger = WandbLogger(args, rank)
    if is_rank0(rank):
        args.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Using device={device}, world_size={world_size}, amp={args.amp}")

    if args.smoke_test:
        distill_records, dpo_records = synthetic_records(
            n=64,
            d_model=args.d_model,
            obs_dim=args.obs_dim,
            goal_dim=args.goal_dim,
        )
    else:
        distill_records = []
        dpo_records = []
        if args.distill_data is not None:
            distill_records = load_records(args.distill_data, ("distill_records", "teacher_records", "records", "data"))
        if args.dpo_data is not None:
            dpo_records = load_records(args.dpo_data, ("dpo_pairs", "pair_records", "dpo_records", "records", "data"))
    distill_records = maybe_limit(distill_records, args.max_distill_records)
    dpo_records = maybe_limit(dpo_records, args.max_dpo_records)
    run_feature_mode = resolve_run_feature_mode(args, distill_records, dpo_records)

    if is_rank0(rank):
        data_metrics = {
            "data/distill_records": float(len(distill_records)),
            "data/dpo_pairs": float(len(dpo_records)),
            f"data/feature_mode/{run_feature_mode}": 1.0,
        }
        data_metrics.update(summarize_reference_path(args.reference_path))
        data_metrics.update(summarize_dpo_records(dpo_records))
        logger.log(data_metrics, step=0)
        print(json.dumps(data_metrics, indent=2, sort_keys=True))

    if args.dry_run:
        if is_rank0(rank):
            print("Dry run complete: data loaded and summarized; no training was started.")
        logger.finish()
        cleanup_distributed(distributed)
        return

    model = ViewPolicyModel(
        d_model=args.d_model,
        obs_dim=args.obs_dim,
        goal_dim=args.goal_dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_feedforward=args.d_feedforward,
        dropout=args.dropout,
    ).to(device)
    freeze_z_mode_unused_modules(model, run_feature_mode)
    if args.init_checkpoint is not None:
        load_checkpoint(args.init_checkpoint, model)
        if is_rank0(rank):
            print(f"Loaded checkpoint: {args.init_checkpoint}")

    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda" else None)

    global_step = 0
    ref_model: Optional[nn.Module] = None

    try:
        if args.stage in {"d1", "both"}:
            d1_dataset = DistillationRecordDataset(distill_records, feature_mode=run_feature_mode)
            d1_train, d1_val = split_train_val(d1_dataset, d1_effective_val_ratio(args), args.seed)
            d1_loader, d1_sampler = make_loader(d1_train, args.batch_size, distributed, True, args.num_workers)
            d1_val_loader, _ = make_loader(d1_val, args.batch_size, distributed, False, args.num_workers) if d1_val is not None else (None, None)
            if is_rank0(rank):
                print(f"D1 feature_mode={d1_dataset.feature_mode}, train={len(d1_train)}, val={len(d1_val) if d1_val else 0}")

            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            d1_scheduler = make_scheduler(optimizer, args, total_steps=args.d1_epochs)
            scaler = make_grad_scaler(enabled=use_fp16_scaler)
            for epoch in range(1, args.d1_epochs + 1):
                if d1_sampler is not None:
                    d1_sampler.set_epoch(epoch)
                train_metrics, global_step = train_d1_epoch(
                    model, d1_loader, optimizer, scaler, device, args, logger, global_step, rank,
                )
                if d1_scheduler is not None:
                    d1_scheduler.step()
                val_metrics = evaluate_d1(model, d1_val_loader, device, args)
                full_eval_loader, selected_eval_loader = select_d1_eval_loaders(d1_loader, d1_val_loader, args)
                full_eval_metrics = evaluate_d1(model, full_eval_loader, device, args)
                dist_metrics = selected_axis_distribution(model, selected_eval_loader, device)
                epoch_metrics = {
                    **{f"d1/train/{key}": value for key, value in train_metrics.items()},
                    **{f"d1/val/{key}": value for key, value in val_metrics.items()},
                    **{f"d1/full_eval/{key}": value for key, value in full_eval_metrics.items()},
                    **{f"d1/selected/{key}": value for key, value in dist_metrics.items()},
                    "epoch": float(epoch),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                }
                if is_rank0(rank):
                    logger.log(epoch_metrics, step=global_step)
                    print(f"D1 epoch {epoch}: {epoch_metrics}")
                    if args.save_every > 0 and epoch % args.save_every == 0:
                        save_checkpoint(
                            args.output_dir / f"d1_epoch_{epoch}.pt",
                            model,
                            optimizer,
                            args,
                            stage="d1",
                            epoch=epoch,
                            metrics=epoch_metrics,
                        )

            if distributed:
                dist.barrier()
            ref_model = copy.deepcopy(unwrap_model(model)).to(device)
            ref_model.eval()
            for param in ref_model.parameters():
                param.requires_grad = False
            if is_rank0(rank):
                save_checkpoint(args.output_dir / "distilled_ref.pt", model, None, args, "d1_ref", args.d1_epochs, {})

        if args.stage in {"d2", "both"}:
            if ref_model is None:
                ref_model = copy.deepcopy(unwrap_model(model)).to(device)
                ref_model.eval()
                for param in ref_model.parameters():
                    param.requires_grad = False
            d2_dataset = DPORecordDataset(dpo_records, feature_mode=run_feature_mode)
            d2_train, d2_val = split_train_val(d2_dataset, args.val_ratio, args.seed + 1009)
            d2_loader, d2_sampler = make_loader(d2_train, args.dpo_batch_size, distributed, True, args.num_workers)
            d2_val_loader, _ = make_loader(d2_val, args.dpo_batch_size, distributed, False, args.num_workers) if d2_val is not None else (None, None)
            if is_rank0(rank):
                print(f"D2 feature_mode={d2_dataset.feature_mode}, train={len(d2_train)}, val={len(d2_val) if d2_val else 0}")

            optimizer = torch.optim.AdamW(model.parameters(), lr=args.dpo_lr, weight_decay=args.weight_decay)
            d2_scheduler = make_scheduler(optimizer, args, total_steps=args.d2_epochs)
            scaler = make_grad_scaler(enabled=use_fp16_scaler)
            for epoch in range(1, args.d2_epochs + 1):
                if d2_sampler is not None:
                    d2_sampler.set_epoch(epoch)
                train_metrics, global_step = train_d2_epoch(
                    model, ref_model, d2_loader, optimizer, scaler, device, args, logger, global_step, rank,
                )
                if d2_scheduler is not None:
                    d2_scheduler.step()
                val_metrics = evaluate_d2(model, ref_model, d2_val_loader, device, args)
                dist_metrics = selected_axis_distribution(model, d2_val_loader or d2_loader, device)
                epoch_metrics = {
                    **{f"d2/train/{key}": value for key, value in train_metrics.items()},
                    **{f"d2/val/{key}": value for key, value in val_metrics.items()},
                    **{f"d2/selected/{key}": value for key, value in dist_metrics.items()},
                    "epoch": float(epoch),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                }
                if is_rank0(rank):
                    logger.log(epoch_metrics, step=global_step)
                    print(f"D2 epoch {epoch}: {epoch_metrics}")
                    if args.save_every > 0 and epoch % args.save_every == 0:
                        save_checkpoint(
                            args.output_dir / f"d2_epoch_{epoch}.pt",
                            model,
                            optimizer,
                            args,
                            stage="d2",
                            epoch=epoch,
                            metrics=epoch_metrics,
                        )

        if distributed:
            dist.barrier()
        if is_rank0(rank):
            save_checkpoint(args.output_dir / "final.pt", model, None, args, args.stage, 0, {})
            print(f"Saved final checkpoint to {args.output_dir / 'final.pt'}")
    finally:
        logger.finish()
        cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
