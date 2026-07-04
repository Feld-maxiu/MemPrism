import argparse
import importlib.util
import json
import shutil
import sys
import types
import uuid
from pathlib import Path

import pytest


def _case_root(case_name: str) -> Path:
    base = Path.cwd() / "tmp_test_mind2web"
    base.mkdir(parents=True, exist_ok=True)
    root = base / f"{case_name}_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def test_load_reference_policies_supports_mind2web_ot_at_yt_and_instruction():
    pytest.importorskip("torch")
    from scripts.preprocess_training_data import load_reference_policies

    case_root = _case_root("mind2web_reference_lookup")
    try:
        path = case_root / "mind2web_reference.jsonl"
        payload = {
            "trajectory_id": "traj-1",
            "instruction": "Search for flights to Boston",
            "steps": [
                {
                    "o_t": '{"page":"search"}',
                    "a_t": '{"action_type":"type","target":"search","value":"Boston"}',
                    "y_t": '{"status":"typed"}',
                },
                {
                    "o_t": '{"page":"results"}',
                    "a_t": '{"action_type":"click","target":"submit","value":null}',
                    "y_t": '{"status":"clicked"}',
                }
            ],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")

        lookup = load_reference_policies([path], dataset_name="mind2web")

        assert lookup[("traj-1", 0)]["observation"] == '{"page":"search"}'
        assert lookup[("traj-1", 0)]["goal"] == "Search for flights to Boston"
        assert lookup[("traj-1", 0)]["action"] == '{"action_type":"type","target":"search","value":"Boston"}'
        assert lookup[("traj-1", 0)]["result"] == '{"status":"typed"}'
        assert lookup[("traj-1", 1)]["prior_events"][0]["o_t"] == '{"page":"search"}'
        assert lookup[("traj-1", 1)]["prior_events"][0]["after_observation"] == '{"page":"results"}'
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_preprocess_text_encoder_prefers_local_repo_folder(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(Tensor=object))

    from scripts.preprocess_training_data import (
        MODEL_NAME,
        resolve_text_encoder_model_path,
    )

    case_root = _case_root("minilm_preprocess_local")
    try:
        local_model = case_root / "sentence-transformers" / "all-MiniLM-L6-v2"
        local_model.mkdir(parents=True)
        (local_model / "config.json").write_text("{}", encoding="utf-8")

        resolved = resolve_text_encoder_model_path(MODEL_NAME, str(case_root))

        assert Path(resolved).resolve() == local_model.resolve()
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_build_distill_record_offline_reference_only_rejects_missing_reference(monkeypatch):
    pytest.importorskip("torch")
    import scripts.generate_memcompiler_distill_data as mod

    def _unexpected_reference_policy(*args, **kwargs):
        raise AssertionError("offline-reference-only should never call reference policy")

    monkeypatch.setattr(mod, "call_reference_policy", _unexpected_reference_policy)
    monkeypatch.setattr(mod, "call_view_teacher", lambda *args, **kwargs: mod.uniform_teacher_distribution()[:3])

    args = argparse.Namespace(
        offline_reference_only=True,
        prefer_existing_reference=True,
        mock=True,
        top_k=3,
        output=Path("mind2web_distill.pt"),
        window_summary_channel="legacy",
        keep_text=False,
        temperature=0.0,
        teacher_temperature=0.0,
    )

    decision = {
        "sample_id": "traj-1:0",
        "trajectory_id": "traj-1",
        "step_idx": 0,
        "observation": '{"page":"search"}',
        "goal": "Search for flights to Boston",
        "events": [],
        "reference_next_action": None,
    }

    with pytest.raises(ValueError, match="reference_next_action"):
        mod.build_distill_record(
            decision=decision,
            client=None,
            target_vlm_spec={"model": "target_vlm", "frozen": True},
            args=args,
        )


def test_generate_mind2web_teacher_actions_defaults_to_action_frequency(monkeypatch):
    import scripts.generate_mind2web_teacher_actions as mod

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_mind2web_teacher_actions.py",
            "--input",
            "mind2web.jsonl",
            "--output",
            "mind2web.pt",
        ],
    )

    args = mod.parse_args()

    assert args.window_summary_channel == "action_frequency"


def test_generate_mind2web_teacher_actions_deepseek_preset_defaults_to_chat(monkeypatch):
    import scripts.generate_mind2web_teacher_actions as mod

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_mind2web_teacher_actions.py",
            "--preset",
            "deepseek",
            "--input",
            "mind2web.jsonl",
            "--output",
            "mind2web.pt",
        ],
    )

    args = mod.parse_args()

    assert mod.resolve_api_config(args)["model"] == "deepseek-chat"


def test_generate_mind2web_teacher_feature_inputs_accept_phi_annotator():
    import scripts.generate_mind2web_teacher_actions as mod
    from agent_system.event_stream.events import OutcomeType, StateDiff, StructuredEvent

    class FakePhiAnnotator:
        def __init__(self):
            self.calls = 0

        def __call__(self, raw):
            self.calls += 1
            return StructuredEvent(
                time=float(raw.m_t.get("timestamp", 0.0)),
                entity="submit_button",
                act_type="click",
                outcome_type=OutcomeType.STATE_UPDATE,
                delta_s=[StateDiff(key="page_state", old_value=None, new_value="submitted")],
            )

    annotator = FakePhiAnnotator()

    stream, features, _ = mod.build_feature_inputs(
        observation='{"page":"results"}',
        goal="Submit the search",
        prior_events=[
            {
                "o_t": '{"page":"search"}',
                "a_t": '{"op":"CLICK","ref":"e1"}',
                "y_t": '{"page":"results"}',
            }
        ],
        window_summary_channel="action_frequency",
        annotator=annotator,
    )

    _, structured_events = stream.get_env_stream(0)
    assert annotator.calls == 1
    assert structured_events[0].entity == "submit_button"
    assert features["global_stats"][1].item() == pytest.approx(1.0)


def test_run_mind2web_distill_pipeline_supports_preprocess_and_offline_reference(monkeypatch):
    import scripts.run_mind2web_distill_pipeline as mod

    calls = []

    def _capture(command, title):
        calls.append((title, command))

    monkeypatch.setattr(mod, "run_command", _capture)
    case_root = _case_root("mind2web_pipeline")
    try:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_mind2web_distill_pipeline.py",
                "--mind2web-data",
                str(case_root / "Mind2Web_ms"),
                "--step",
                "prepare+B+preprocess",
                "--trajectory-out",
                str(case_root / "reference.jsonl"),
                "--distill-out",
                str(case_root / "mind2web_distill_records.pt"),
                "--distill-jsonl",
                str(case_root / "mind2web_distill_records.jsonl"),
                "--preprocessed-output-dir",
                str(case_root / "preprocessed"),
                "--preprocess-prefix",
                "mind2web_train",
            ],
        )

        assert mod.main() == 0

        assert [title for title, _ in calls] == [
            "Prepare Mind2Web offline human trajectories as MemCompiler reference JSONL",
            "Step B: DeepSeek action-conditioned teacher view generation on Mind2Web offline trajectories",
            "Preprocess Mind2Web Step B records into canonical planner training tensors",
        ]

        _, distill_cmd = calls[1]
        assert distill_cmd[:2] == [sys.executable, "scripts/generate_mind2web_teacher_actions.py"]
        assert "--preset" in distill_cmd
        assert "deepseek" in distill_cmd
        assert "--offline-reference-only" in distill_cmd
        assert "--use-trajectory-actions-as-reference" not in distill_cmd
        assert "--window-summary-channel" in distill_cmd
        assert "action_frequency" in distill_cmd

        _, preprocess_cmd = calls[2]
        assert preprocess_cmd[:2] == [sys.executable, "scripts/preprocess_training_data.py"]
        assert "--no-dpo" in preprocess_cmd
        assert "--dataset-name" in preprocess_cmd
        assert "mind2web" in preprocess_cmd
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_run_mind2web_planner_sft_script_contains_full_offline_pipeline_contract():
    script_path = Path("scripts/run_mind2web_planner_sft.sh")
    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")

    expected_snippets = [
        'MIND2WEB_DATA="${MIND2WEB_DATA:-/home/Administrator/.cache/Mind2Web_ms}"',
        'TRAIN_NPROC="${TRAIN_NPROC:-4}"',
        'python "${REPO_ROOT}/scripts/run_mind2web_distill_pipeline.py"',
        '--step "${PIPELINE_STEP}"',
        'TEACHER_PRESET="${TEACHER_PRESET:-deepseek}"',
        '--teacher-preset "${TEACHER_PRESET}"',
        'WINDOW_SUMMARY_CHANNEL="${WINDOW_SUMMARY_CHANNEL:-action_frequency}"',
        '--window-summary-channel "${WINDOW_SUMMARY_CHANNEL}"',
        "--no-dpo",
        'torchrun --standalone --nproc_per_node="${TRAIN_NPROC}"',
        'python "${REPO_ROOT}/scripts/train_memcompiler_view_planner.py"',
        '--stage "d1"',
        '--feature-mode "encoder"',
    ]

    for snippet in expected_snippets:
        assert snippet in content


def test_run_mind2web_planner_phi_transition_eval_script_contains_vllm_launcher_contract():
    script_path = Path("scripts/run_mind2web_planner_phi_transition_eval.sh")
    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")

    expected_snippets = [
        'PLANNER_CKPT="${PLANNER_CKPT:-checkpoints/planner_mind2web_phi_tau2_then_tau0_calib_lr2e6/d1_epoch_1.pt}"',
        'POLICY_MODEL="${POLICY_MODEL:-/home/Administrator/models/Qwen2.5-VL-7B-Instruct}"',
        'SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$(basename "${POLICY_MODEL}")}"',
        'POLICY_PORT="${POLICY_PORT:-8000}"',
        'POLICY_GPUS="${POLICY_GPUS:-0,1,2,3}"',
        'POLICY_TP="${POLICY_TP:-4}"',
        'MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"',
        'trap cleanup EXIT',
        'CUDA_VISIBLE_DEVICES="${POLICY_GPUS}" vllm serve "${POLICY_MODEL_PATH}"',
        '--served-model-name "${SERVED_MODEL_NAME}"',
        'curl -s "http://localhost:${POLICY_PORT}/health"',
        'python "${REPO_ROOT}/scripts/evaluate_memcompiler_planner_mind2web.py"',
        '--planner-checkpoint "${PLANNER_CKPT_PATH}"',
        '--api-base "http://localhost:${POLICY_PORT}/v1"',
        '--phi-api-base "http://localhost:${POLICY_PORT}/v1"',
        '--model-name "${SERVED_MODEL_NAME}"',
        '--phi-model-name "${PHI_MODEL_NAME}"',
        '--tokenizer-path "${POLICY_MODEL_PATH}"',
    ]

    for snippet in expected_snippets:
        assert snippet in content


def test_build_mind2web_teacher_payload_includes_current_reference_and_prior_expert_actions():
    import scripts.generate_mind2web_teacher_actions as mod

    traj = {
        "trajectory_id": "traj-1",
        "goal": "Search for flights to Boston",
        "steps": [
            {
                "o_t": '{"page":"search"}',
                "a_t": '{"action_type":"type","target":"search","value":"Boston"}',
                "y_t": '{"status":"typed"}',
                "reference_next_action": {"action_type": "type", "target": "search", "value": "Boston"},
                "metadata": {"human_action_repr": 'TYPE: Search -> "Boston"'},
            },
            {
                "o_t": '{"page":"results"}',
                "a_t": '{"action_type":"click","target":"submit","value":null}',
                "y_t": '{"status":"submitted"}',
                "reference_next_action": {"action_type": "click", "target": "submit", "value": None},
                "metadata": {"human_action_repr": "CLICK: Submit"},
            },
        ],
    }

    payload = mod.build_mind2web_teacher_payload(traj, step_idx=1)

    assert payload["observation"] == '{"page":"results"}'
    assert payload["goal"] == "Search for flights to Boston"
    assert payload["reference_next_action"] == {"action_type": "click", "target": "submit", "value": None}
    assert payload["prior_expert_actions"] == [
        {"step_idx": 0, "expert_action": {"action_type": "type", "target": "search", "value": "Boston"}}
    ]
    assert payload["prior_events"][0]["expert_action"] == {"action_type": "type", "target": "search", "value": "Boston"}
    assert payload["prior_events"][0]["after_observation"] == '{"page":"results"}'
    assert set(payload["prior_events"][0]["mind2web_phi_event"]) == {
        "before_clean_html",
        "action",
        "after_clean_html",
    }


def _candidate_window_observation(target_id: str, title: str, snippet: str) -> str:
    return json.dumps(
        {
            "html_context_mode": "candidate_windows",
            "html_context": [{"backend_node_id": target_id, "snippet": snippet}],
            "operation_hint": {"op": "CLICK", "value": ""},
            "positive_candidates": [
                {
                    "backend_node_id": target_id,
                    "tag": "a",
                    "attributes": {
                        "backend_node_id": target_id,
                        "title": title,
                        "is_clickable": "true",
                    },
                    "is_original_target": False,
                    "is_top_level_target": True,
                }
            ],
            "negative_candidates": [],
            "chosen_target": {
                "backend_node_id": target_id,
                "tag": "a",
                "attributes": {
                    "backend_node_id": target_id,
                    "title": title,
                    "is_clickable": "true",
                },
            },
            "html_stats": {
                "original_cleaned_html_chars": len(snippet),
                "snippet_count": 1,
                "snippet_chars": len(snippet),
            },
        },
        ensure_ascii=False,
    )


def test_mind2web_teacher_event_context_uses_summary_history_not_raw_observations():
    import scripts.generate_mind2web_teacher_actions as mod

    raw_marker = "RAW_HTML_SHOULD_NOT_ENTER_TEACHER_CONTEXT"
    prior_observation = json.loads(
        _candidate_window_observation(
            "1",
            "Menu",
            "<header>Solar Panels Powerwall Menu</header>",
        )
    )
    prior_observation["raw_html"] = raw_marker
    traj = {
        "trajectory_id": "traj-summary",
        "goal": "Find destination charging locations",
        "steps": [
            {
                "o_t": json.dumps(prior_observation, ensure_ascii=False),
                "a_t": '{"action_type":"click","target":"menu","value":null}',
                "y_t": '{"executed_operation":{"op":"CLICK"},"target":{"tag":"button","attributes":{"title":"Menu"}}}',
                "reference_next_action": {"action_type": "click", "target": "menu", "value": None},
            },
            {
                "o_t": _candidate_window_observation(
                    "2",
                    "Find Us",
                    "Destination Charging : Power at Your Destination. Find Us Learn More",
                ),
                "a_t": '{"action_type":"click","target":"find us","value":null}',
                "y_t": '{"executed_operation":{"op":"CLICK"},"target":{"tag":"a","attributes":{"title":"Find Us"}}}',
                "reference_next_action": {"action_type": "click", "target": "find us", "value": None},
            },
        ],
    }

    payload = mod.build_mind2web_teacher_payload(traj, step_idx=1)
    context = mod.build_teacher_event_context(payload)

    assert payload["observation_summary"]["focus_label"] == "Find Us"
    assert payload["prior_summary_events"][0]["summary"]["focus_label"] == "Menu"
    assert payload["prior_summary_events"][0]["expert_action"]["action_type"] == "click"
    assert payload["prior_summary_events"][0]["outcome_summary"]["target_label"] == "Menu"
    assert "prior_summary_events" in context
    assert "summary_diffs" in context
    assert raw_marker not in context
    assert '"o_t"' not in context


def test_mind2web_summary_teacher_prompt_is_separate_from_default_teacher_prompt():
    spec = importlib.util.spec_from_file_location(
        "teacher_file_for_mind2web_prompt_test",
        Path("agent_system/view_planner/training/teacher.py").resolve(),
    )
    teacher = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = teacher
    spec.loader.exec_module(teacher)

    prompt = teacher.build_mind2web_action_conditioned_view_teacher_prompt(
        current_summary={"surface_state": "content_section", "focus_label": "Find Us"},
        goal="Find destination charging locations",
        history=[
            {
                "step_idx": 0,
                "summary": {"surface_state": "navigation_header", "focus_label": "Menu"},
                "expert_action": {"action_type": "click", "target": "menu", "value": None},
                "outcome_summary": {"executed_op": "CLICK", "target_label": "Menu"},
            }
        ],
        reference_next_action={"action_type": "click", "target": "find us", "value": None},
        summary_diffs=[],
        top_k=3,
    )

    assert "Mind2Web" in prompt
    assert "current_summary" in prompt
    assert "prior_summary_events" in prompt
    assert "raw HTML" in prompt
    assert "EntityState" in prompt

    legacy_prompt = teacher.build_action_conditioned_view_teacher_prompt(
        observation="obs",
        goal="goal",
        event_stream="events",
        reference_next_action={"action": "look"},
        top_k=3,
    )
    assert "Input JSON" in legacy_prompt
    assert "current_summary" not in legacy_prompt


def test_mind2web_eval_selects_planner_view_actions_before_teacher_actions():
    import scripts.evaluate_optical_view_vs_text_mind2web as mod

    distill_record = {
        "teacher_top_actions": [
            {"tau": "TemporalTrace", "window": "recent_short", "filter": "all", "gamma": "medium"}
        ]
    }
    decision = {"trajectory_id": "traj-1", "step_idx": 2}

    def fake_planner_predictor(dp):
        assert dp is decision
        return {"tau": "ActionEffect", "window": "recent_short", "filter": "all", "gamma": "fine"}, 38

    actions = mod.select_view_actions_for_decision(
        view_source="planner",
        distill_record=distill_record,
        decision_point=decision,
        planner_predictor=fake_planner_predictor,
    )

    assert actions == [
        {
            "a_view": {"tau": "ActionEffect", "window": "recent_short", "filter": "all", "gamma": "fine"},
            "source": "planner",
            "planner_action_idx": 38,
        }
    ]


def test_mind2web_eval_saves_rendered_view_images():
    import scripts.evaluate_optical_view_vs_text_mind2web as mod
    from PIL import Image

    case_root = _case_root("mind2web_rendered_views")
    try:
        image = Image.new("RGB", (16, 12), "white")
        image_b64 = mod.encode_image_base64(image)
        metadata = [{"source": "planner_view"}]

        paths = mod.save_rendered_view_images(
            save_dir=str(case_root),
            trajectory_id="traj/with spaces",
            step_idx=3,
            images_base64=[image_b64],
            image_metadata=metadata,
        )

        assert len(paths) == 1
        saved = Path(paths[0])
        assert saved.exists()
        assert saved.name == "view_01.png"
        assert metadata[0]["path"] == str(saved)
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_build_teacher_record_handles_prior_events_global_stats_schema(monkeypatch):
    pytest.importorskip("torch")
    import scripts.generate_mind2web_teacher_actions as mod
    from agent_system.view_planner.training.teacher import uniform_teacher_distribution

    monkeypatch.setattr(mod, "call_view_teacher", lambda *args, **kwargs: uniform_teacher_distribution()[:3])

    payload = {
        "sample_id": "traj-1:1",
        "trajectory_id": "traj-1",
        "step_idx": 1,
        "observation": '{"page":"results"}',
        "goal": "Search for flights to Boston",
        "prior_events": [
            {
                "step_idx": 0,
                "o_t": '{"page":"search"}',
                "a_t": '{"action_type":"type","target":"search","value":"Boston"}',
                "y_t": '{"status":"typed"}',
                "expert_action": {"action_type": "type", "target": "search", "value": "Boston"},
            }
        ],
        "prior_expert_actions": [
            {"step_idx": 0, "expert_action": {"action_type": "type", "target": "search", "value": "Boston"}}
        ],
        "reference_next_action": {"action_type": "click", "target": "submit", "value": None},
    }
    args = argparse.Namespace(
        offline_reference_only=True,
        top_k=3,
        output=Path("mind2web_distill.pt"),
        window_summary_channel="legacy",
        keep_text=False,
    )

    record = mod.build_teacher_record(
        payload=payload,
        client=None,
        target_vlm_spec={"model": "target_vlm", "frozen": True},
        args=args,
    )

    assert record["sample_id"] == "traj-1:1"
    assert record["global_stats"].numel() == 5


def test_preprocess_rebuilds_event_features_from_existing_distill_labels(monkeypatch):
    torch = pytest.importorskip("torch")
    import scripts.preprocess_training_data as mod
    from agent_system.event_stream.events import OutcomeType, StateDiff, StructuredEvent

    class FakeEncoder:
        def get_embedding_dimension(self):
            return 384

        def encode(self, texts, **_kwargs):
            return torch.ones((len(texts), 384), dtype=torch.float32)

    class FakePhiAnnotator:
        def __call__(self, raw):
            return StructuredEvent(
                time=float(raw.m_t.get("timestamp", 0.0)),
                entity="submit_button",
                act_type="click",
                outcome_type=OutcomeType.STATE_UPDATE,
                delta_s=[StateDiff(key="page_state", new_value="submitted")],
            )

    monkeypatch.setattr(mod, "_build_text_encoder", lambda: FakeEncoder())

    preprocessor = mod.Preprocessor()
    distill_records = [
        {
            "sample_id": "traj-1:1",
            "trajectory_id": "traj-1",
            "step_idx": 1,
            "q_T": [1.0] + [0.0] * 143,
            "action_costs": [0.0] * 144,
            "teacher_top_actions": [{"a_view": {"type": "dummy"}}],
            "global_stats": [0.0] * 8,
            "window_summary": [0.0] * 128,
        }
    ]
    ref_lookup = {
        ("traj-1", 1): {
            "observation": '{"page":"results"}',
            "goal": "Submit the search",
            "prior_events": [
                {
                    "o_t": '{"page":"search"}',
                    "a_t": '{"op":"CLICK","ref":"e1"}',
                    "y_t": '{"page":"results"}',
                }
            ],
        }
    }

    distill_out, _ = preprocessor.process(
        distill_records,
        ref_lookup,
        dataset_name="mind2web",
        build_dpo_pairs=False,
        rebuild_event_features=True,
        window_summary_channel="action_frequency",
        annotator=FakePhiAnnotator(),
    )

    rebuilt = distill_out[0]
    assert rebuilt["q_T"][0].item() == pytest.approx(1.0)
    assert rebuilt["teacher_top_actions"] == [{"a_view": {"type": "dummy"}}]
    assert rebuilt["global_stats"][1].item() == pytest.approx(1.0)
    assert rebuilt["global_stats"][7].item() == pytest.approx(1.0)
    assert rebuilt["window_summary"][0].item() == pytest.approx(1.0)
