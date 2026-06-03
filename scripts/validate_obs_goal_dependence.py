#!/usr/bin/env python3
"""Hard validation: does the planner actually depend on obs_embed/goal_embed?

Strategy:
  1. Fix event-stream features (window_summary + global_stats) from real data.
  2. Systematically replace obs_embed / goal_embed with:
     - zeros
     - random noise
     - embeddings from other (unrelated) samples
  3. For each perturbation, record:
     - Top-1 action change rate
     - Top-3 overlap
     - Joint distribution change (JS distance)
     - Marginal distribution changes (tau, sigma, gamma)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from agent_system.view_planner.encoder import MiniLMTextEncoder
from agent_system.view_planner.planner import ViewPlanner
from agent_system.view_compiler.view_types import ALL_VIEW_ACTIONS, get_action_by_index
from scripts.train_memcompiler_view_planner import ViewPolicyModel, load_torch


def load_model(checkpoint_path: Path, device: torch.device) -> ViewPolicyModel:
    checkpoint = load_torch(checkpoint_path)
    cfg = checkpoint.get("config", {})
    model = ViewPolicyModel(
        d_model=int(cfg.get("d_model", 512)),
        obs_dim=int(cfg.get("obs_dim", 384)),
        goal_dim=int(cfg.get("goal_dim", 384)),
        n_heads=int(cfg.get("n_heads", 8)),
        n_layers=int(cfg.get("n_layers", 4)),
        d_feedforward=int(cfg.get("d_feedforward", 1024)),
        dropout=float(cfg.get("dropout", 0.1)),
    )
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    else:
        if "encoder_state_dict" in checkpoint:
            model.encoder.load_state_dict(checkpoint["encoder_state_dict"], strict=False)
        if "planner_state_dict" in checkpoint:
            model.planner.load_state_dict(checkpoint["planner_state_dict"], strict=False)
    model.to(device)
    model.eval()
    return model


def js_distance(p: torch.Tensor, q: torch.Tensor) -> float:
    """Jensen-Shannon distance (sqrt of JS divergence)."""
    m = 0.5 * (p + q)
    kl_pm = float(F.kl_div(m.log(), p, reduction="sum", log_target=False))
    kl_qm = float(F.kl_div(m.log(), q, reduction="sum", log_target=False))
    js_div = 0.5 * (kl_pm + kl_qm)
    return js_div


def top_k_overlap(logits_a: torch.Tensor, logits_b: torch.Tensor, k: int = 1) -> float:
    top_a = set(torch.topk(logits_a, k).indices.tolist())
    top_b = set(torch.topk(logits_b, k).indices.tolist())
    return len(top_a & top_b) / k


def predict_full(model: ViewPolicyModel, batch: Dict[str, torch.Tensor], device: torch.device):
    obs = batch["obs_embed"].to(device)
    goal = batch["goal_embed"].to(device)
    win = batch["window_summary"].to(device)
    stats = batch["global_stats"].to(device)
    with torch.no_grad():
        z_t = model.encoder(obs, goal, win, stats)
        joint_logits = model.planner.forward_joint_logits(z_t)
        diag = model.planner.forward_diagnostics(z_t)
    return {
        "z_t": z_t,
        "joint_logits": joint_logits.cpu(),
        "joint_probs": torch.softmax(joint_logits, dim=-1).cpu(),
        "logits_tau": diag[0].cpu(),
        "logits_sigma": diag[1].cpu(),
        "logits_gamma": diag[2].cpu(),
    }


def run_validation(
    model: ViewPolicyModel,
    records: list,
    device: torch.device,
    num_samples: int = 200,
    seed: int = 42,
):
    rng = np.random.RandomState(seed)
    indices = rng.choice(len(records), size=min(num_samples, len(records)), replace=False)

    # Collect all embeddings for shuffling
    all_obs_embeds = torch.stack([records[i]["obs_embed"] for i in indices])
    all_goal_embeds = torch.stack([records[i]["goal_embed"] for i in indices])
    all_window = torch.stack([records[i]["window_summary"] for i in indices])
    all_stats = torch.stack([records[i]["global_stats"] for i in indices])

    n = len(indices)

    # Build baseline batch
    baseline_batch = {
        "obs_embed": all_obs_embeds,
        "goal_embed": all_goal_embeds,
        "window_summary": all_window,
        "global_stats": all_stats,
    }
    baseline = predict_full(model, baseline_batch, device)
    baseline_top1 = torch.argmax(baseline["joint_logits"], dim=-1).tolist()

    results: Dict[str, Dict[str, float]] = {}

    def eval_replacement(name: str, obs: torch.Tensor, goal: torch.Tensor):
        batch = {
            "obs_embed": obs,
            "goal_embed": goal,
            "window_summary": all_window,
            "global_stats": all_stats,
        }
        out = predict_full(model, batch, device)
        top1 = torch.argmax(out["joint_logits"], dim=-1).tolist()

        top1_change = sum(1 for a, b in zip(baseline_top1, top1) if a != b) / n
        top3_overlap = np.mean([
            top_k_overlap(baseline["joint_logits"][i], out["joint_logits"][i], k=3)
            for i in range(n)
        ])
        js_dists = np.array([
            js_distance(baseline["joint_probs"][i], out["joint_probs"][i])
            for i in range(n)
        ])
        js_mean = float(np.mean(js_dists))
        js_std = float(np.std(js_dists))

        tau_change = sum(
            1 for i in range(n)
            if torch.argmax(baseline["logits_tau"][i]).item() != torch.argmax(out["logits_tau"][i]).item()
        ) / n
        sigma_change = sum(
            1 for i in range(n)
            if torch.argmax(baseline["logits_sigma"][i]).item() != torch.argmax(out["logits_sigma"][i]).item()
        ) / n
        gamma_change = sum(
            1 for i in range(n)
            if torch.argmax(baseline["logits_gamma"][i]).item() != torch.argmax(out["logits_gamma"][i]).item()
        ) / n

        results[name] = {
            "top1_change_rate": top1_change,
            "top3_overlap": top3_overlap,
            "js_mean": js_mean,
            "js_std": js_std,
            "tau_marginal_change": tau_change,
            "sigma_marginal_change": sigma_change,
            "gamma_marginal_change": gamma_change,
        }

    # 1. Baseline (no change)
    eval_replacement("baseline_self", all_obs_embeds.clone(), all_goal_embeds.clone())

    # 2. Zero obs
    zero_obs = torch.zeros_like(all_obs_embeds)
    eval_replacement("obs_zero", zero_obs, all_goal_embeds.clone())

    # 3. Random obs
    random_obs = torch.randn_like(all_obs_embeds)
    eval_replacement("obs_random", random_obs, all_goal_embeds.clone())

    # 4. Shuffled obs (embeddings from other samples)
    shuffled_obs = all_obs_embeds[torch.randperm(n)]
    eval_replacement("obs_shuffled", shuffled_obs, all_goal_embeds.clone())

    # 5. Zero goal
    zero_goal = torch.zeros_like(all_goal_embeds)
    eval_replacement("goal_zero", all_obs_embeds.clone(), zero_goal)

    # 6. Random goal
    random_goal = torch.randn_like(all_goal_embeds)
    eval_replacement("goal_random", all_obs_embeds.clone(), random_goal)

    # 7. Shuffled goal
    shuffled_goal = all_goal_embeds[torch.randperm(n)]
    eval_replacement("goal_shuffled", all_obs_embeds.clone(), shuffled_goal)

    # 8. Both zero
    eval_replacement("both_zero", zero_obs, zero_goal)

    # 9. Both random
    eval_replacement("both_random", random_obs, random_goal)

    # 10. Both shuffled (independent shuffles)
    both_shuffled_obs = all_obs_embeds[torch.randperm(n)]
    both_shuffled_goal = all_goal_embeds[torch.randperm(n)]
    eval_replacement("both_shuffled", both_shuffled_obs, both_shuffled_goal)

    # 11. Same obs, same goal (constant across all samples)
    constant_obs = all_obs_embeds[0:1].expand(n, -1)
    constant_goal = all_goal_embeds[0:1].expand(n, -1)
    eval_replacement("constant_o_g", constant_obs, constant_goal)

    return results, baseline


def main():
    parser = argparse.ArgumentParser(description="Validate obs/goal embedding dependence")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default="data/memcompiler/preprocessed/alfworld_test_distill.pt")
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device}")

    print(f"Loading data from {args.data}...")
    data = load_torch(args.data)
    records = data.get("distill_records", data) if isinstance(data, dict) else data
    if isinstance(records, dict):
        records = list(records.values())
    print(f"  Records: {len(records)}")

    print(f"Loading model from {args.checkpoint}...")
    model = load_model(args.checkpoint, device)
    print(f"  Model loaded. Params: {sum(p.numel() for p in model.parameters()):,}")

    print(f"\nRunning hard validation with {args.num_samples} samples...")
    results, baseline = run_validation(model, records, device, num_samples=args.num_samples, seed=args.seed)

    print("\n" + "=" * 90)
    print("HARD VALIDATION RESULTS")
    print("=" * 90)
    print(f"{'Condition':<22} {'Top1Δ':>8} {'Top3Overlap':>12} {'JS(mean)':>10} {'JS(std)':>10} {'τΔ':>8} {'σΔ':>8} {'γΔ':>8}")
    print("-" * 90)

    condition_order = [
        "baseline_self", "obs_zero", "obs_random", "obs_shuffled",
        "goal_zero", "goal_random", "goal_shuffled",
        "both_zero", "both_random", "both_shuffled", "constant_o_g",
    ]

    for cond in condition_order:
        r = results.get(cond)
        if r is None:
            continue
        print(
            f"{cond:<22} {r['top1_change_rate']:>8.1%} "
            f"{r['top3_overlap']:>12.1%} "
            f"{r['js_mean']:>10.6f} {r['js_std']:>10.6f} "
            f"{r['tau_marginal_change']:>8.1%} "
            f"{r['sigma_marginal_change']:>8.1%} "
            f"{r['gamma_marginal_change']:>8.1%}"
        )

    print("-" * 90)

    # Interpret
    obs_zero = results["obs_zero"]["top1_change_rate"]
    goal_zero = results["goal_zero"]["top1_change_rate"]
    both_zero = results["both_zero"]["top1_change_rate"]
    obs_shuffled = results["obs_shuffled"]["top1_change_rate"]
    goal_shuffled = results["goal_shuffled"]["top1_change_rate"]
    baseline_self = results["baseline_self"]["top1_change_rate"]

    print("\nInterpretation:")
    print(f"  Baseline self-check (should be 0%): {baseline_self:.1%}")
    print(f"  Zero obs → top1 changes: {obs_zero:.1%}")
    print(f"  Zero goal → top1 changes: {goal_zero:.1%}")
    print(f"  Zero both → top1 changes: {both_zero:.1%}")
    print(f"  Shuffled obs → top1 changes: {obs_shuffled:.1%}")
    print(f"  Shuffled goal → top1 changes: {goal_shuffled:.1%}")

    if obs_zero < 0.05 and goal_zero < 0.05 and both_zero < 0.05:
        print("\n  *** VERDICT: Model is essentially IGNORING obs_embed and goal_embed. ***")
        print("  *** The planner relies almost entirely on window_summary and global_stats. ***")
    elif max(obs_zero, goal_zero) < 0.20:
        print("\n  *** VERDICT: Model shows WEAK dependence on obs_embed/goal_embed. ***")
        print("  *** window_summary/global_stats are the dominant features. ***")
    else:
        print("\n  *** VERDICT: Model DOES depend on obs_embed/goal_embed. ***")


if __name__ == "__main__":
    main()