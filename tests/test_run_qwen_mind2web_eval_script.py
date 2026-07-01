from pathlib import Path


def test_run_qwen_mind2web_eval_script_contains_expected_launcher_contract():
    script_path = Path("scripts/run_qwen_mind2web_eval.sh")
    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")

    expected_snippets = [
        'POLICY_MODEL="${POLICY_MODEL:-/home/Administrator/models/Qwen2.5-VL-7B-Instruct}"',
        'MIND2WEB_DATA="${MIND2WEB_DATA:-/home/Administrator/.cache/Mind2Web_ms}"',
        'INDEX_PARQUET="${INDEX_PARQUET:-data/mind2web_evolvingrl_style/test.parquet}"',
        'POLICY_GPUS="${POLICY_GPUS:-0,1,2,3}"',
        'POLICY_TP="${POLICY_TP:-4}"',
        'MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"',
        '--served-model-name "${SERVED_MODEL_NAME}"',
        'curl -s "http://localhost:${POLICY_PORT}/health"',
        'python "${REPO_ROOT}/scripts/evaluate_qwen_mind2web.py"',
        '--mind2web-data "${MIND2WEB_DATA}"',
        '--index-parquet "${INDEX_PARQUET_PATH}"',
        '--api-base "http://localhost:${POLICY_PORT}/v1"',
        'trap cleanup EXIT',
    ]

    for snippet in expected_snippets:
        assert snippet in content
