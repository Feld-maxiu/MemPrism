#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_memcompiler_view_planner import (
    DPORecordDataset,
    ViewPolicyModel,
    evaluate_d2,
    load_checkpoint,
    load_torch,
    make_loader,
    make_scheduler,
    save_checkpoint,
    split_train_val,
    train_d2_epoch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Step D2 from prebuilt ALFWorld DPO pairs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dpo-data", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--amp", choices=["none", "fp16", "bf16"], default="bf16")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--feature-mode", choices=["auto", "encoder", "z"], default="auto")
    parser.add_argument("--lr-schedule", choices=["none", "cosine"], default="cosine")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=50)
    return parser.parse_args()


def build_model_from_checkpoint(path: Path, device: torch.device) -> ViewPolicyModel:
    checkpoint = load_torch(path)
    cfg = dict(checkpoint.get("config", {}) or {})
    defaults = {
        "d_model": 512,
        "obs_dim": 384,
        "goal_dim": 384,
        "n_heads": 8,
        "n_layers": 4,
        "d_feedforward": 1024,
        "dropout": 0.1,
    }
    for k, v in defaults.items():
        cfg.setdefault(k, v)
    model = ViewPolicyModel(
        d_model=int(cfg["d_model"]),
        obs_dim=int(cfg["obs_dim"]),
        goal_dim=int(cfg["goal_dim"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        d_feedforward=int(cfg["d_feedforward"]),
        dropout=float(cfg["dropout"]),
    )
    load_checkpoint(path, model)
    model.to(device)
    return model


def unwrap_records(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        for key in ("dpo_records", "records", "data"):
            if key in obj:
                return obj[key]
    return obj


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    raw_obj = load_torch(args.dpo_data)
    records = unwrap_records(raw_obj)
    dataset = DPORecordDataset(records, feature_mode=args.feature_mode)
    train_dataset, val_dataset = split_train_val(dataset, args.val_ratio, args.seed)
    train_loader, _ = make_loader(train_dataset, args.batch_size, False, True, args.num_workers)
    val_loader, _ = make_loader(val_dataset, args.batch_size, False, False, args.num_workers) if val_dataset is not None else (None, None)

    model = build_model_from_checkpoint(args.init_checkpoint, device)
    ref_model = build_model_from_checkpoint(args.init_checkpoint, device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = make_scheduler(optimizer, args, total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp == "fp16" and device.type == "cuda"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_log = []
    global_step = 0
    best_val = None

    for epoch in range(1, args.epochs + 1):
        train_metrics, global_step = train_d2_epoch(
            model=model,
            ref_model=ref_model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            args=args,
            logger=None,
            global_step=global_step,
            rank=0,
        )
        if scheduler is not None:
            scheduler.step()
        val_metrics = evaluate_d2(model, ref_model, val_loader, device, args) if val_loader is not None else {}
        record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            **{f"d2/train/{k}": v for k, v in train_metrics.items()},
            **{f"d2/val/{k}": v for k, v in val_metrics.items()},
        }
        metrics_log.append(record)
        print(json.dumps(record, ensure_ascii=False))
        save_checkpoint(args.output_dir / f"d2_epoch_{epoch}.pt", model, optimizer, args, "d2", epoch, record)
        current_val = val_metrics.get("total_loss") if val_metrics else train_metrics.get("total_loss")
        if current_val is not None and (best_val is None or current_val < best_val):
            best_val = current_val
            save_checkpoint(args.output_dir / "best.pt", model, optimizer, args, "d2", epoch, record)

    save_checkpoint(args.output_dir / "final.pt", model, optimizer, args, "d2", args.epochs, metrics_log[-1] if metrics_log else {})
    with (args.output_dir / "metrics.jsonl").open("w", encoding="utf-8") as f:
        for row in metrics_log:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
