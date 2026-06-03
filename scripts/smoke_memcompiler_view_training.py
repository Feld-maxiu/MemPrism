"""Smoke test for the MemCompiler view-planner training flow.

This uses mock teacher/reference/target-VLM outputs. It verifies that the
current code can run Step D1 soft distillation, Step C candidate verification,
DPO pair construction, and one Step D2 DPO update without requiring a real VLM.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.event_stream.annotator import EventAnnotator
from agent_system.event_stream.event_stream import EventStream
from agent_system.event_stream.events import RawEvent
from agent_system.view_compiler.compiler import OpticCompiler
from agent_system.view_planner import ViewPlanner
from agent_system.view_planner.training import (
    DPOPairDataset,
    DPOTrainer,
    SoftDistillationTrainer,
    build_candidate_views,
    construct_dpo_pairs,
    lightweight_structural_action_costs,
    normalize_teacher_distribution,
    score_candidates,
    teacher_distribution_to_dense,
)


def build_mock_stream() -> EventStream:
    stream = EventStream(batch_size=1)
    annotator = EventAnnotator()
    for i in range(8):
        result = "error: failed" if i == 3 else f"ok_{i}"
        raw = RawEvent(
            o_t=f"obs_{i}",
            a_t=f"click[button_{i}]",
            y_t=result,
            r_t=0.0,
        )
        stream.append(raw, annotator(raw), env_idx=0)
    return stream


def main() -> None:
    torch.manual_seed(7)

    planner = ViewPlanner(d_model=256)
    z_t = torch.randn(1, 256)
    stream = build_mock_stream()
    compiler = OpticCompiler()
    teacher_dist = normalize_teacher_distribution({
        "teacher_distribution": [
            {
                "a_view": {
                    "tau": "ActionEffect",
                    "window": "recent_short",
                    "filter": "exception",
                    "gamma": "medium",
                },
                "score": 0.7,
            },
            {
                "a_view": {
                    "tau": "TemporalTrace",
                    "window": "recent_short",
                    "filter": "all",
                    "gamma": "coarse",
                },
                "score": 0.3,
            },
        ]
    })

    q_t = torch.tensor([teacher_distribution_to_dense(teacher_dist)], dtype=torch.float32)
    action_costs = lightweight_structural_action_costs(stream).unsqueeze(0)
    distill = SoftDistillationTrainer(planner, lr=1e-4)
    d1_metrics = distill.train_step(z_t, q_t, action_costs=action_costs)
    ref_planner = distill.make_reference_planner()

    candidates = build_candidate_views(z_t, teacher_dist, planner, K=12, seed=13)
    reference_action = {"action_type": "click", "target": "submit", "value": None}
    call_count = {"n": 0}

    def fake_target_vlm(observation, goal, view):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {"action_type": "click", "target": "submit", "value": None}
        return {"action_type": "type", "target": "search", "value": "wrong"}

    scored = score_candidates(
        candidates,
        compiler=compiler,
        event_stream=stream,
        observation="current obs",
        goal="goal",
        reference_next_action=reference_action,
        target_vlm_predict_action=fake_target_vlm,
        n_samples=1,
    )
    pairs = construct_dpo_pairs(z_t.squeeze(0), scored, margin=0.25)
    if not pairs:
        raise RuntimeError("Expected at least one DPO pair from mock verification.")

    pair_dataset = DPOPairDataset.from_pair_records(pairs)
    train_z, plus, minus = pair_dataset[0]
    dpo = DPOTrainer(planner, ref_planner, lr=1e-4)
    d2_metrics = dpo.train_step(
        train_z.unsqueeze(0),
        torch.tensor([plus]),
        torch.tensor([minus]),
    )

    print("MemCompiler view-training smoke passed")
    print("D1:", {k: round(v, 4) for k, v in d1_metrics.items()})
    print("candidates:", len(candidates), "pairs:", len(pairs))
    print(
        "D2:",
        {
            k: round(v, 4)
            for k, v in d2_metrics.items()
            if k in {"dpo_loss", "kl_to_ref", "total_loss"}
        },
    )


if __name__ == "__main__":
    main()
