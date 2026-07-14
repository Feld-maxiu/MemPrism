import os
from unittest.mock import patch

from agent_system.environments.env_package.eb_alfred import parallel_eval


def _config():
    return {
        "model_name": "model",
        "model_type": "remote",
        "n_shots": 0,
        "down_sample_ratio": 1.0,
        "language_only": 0,
        "exp_name": "display-test",
        "chat_history": 0,
        "detection_box": 0,
        "multistep": 0,
        "resolution": 500,
        "env_feedback": 1,
        "tp": 1,
        "planner_checkpoint": "",
    }


class _FakeProcess:
    stdout = ()
    returncode = 0

    def wait(self):
        return self.returncode


def test_launch_workers_assigns_one_unique_x_display_per_worker():
    environments = []

    def fake_popen(cmd, env, **kwargs):
        environments.append(dict(env))
        return _FakeProcess()

    with patch.dict(
        os.environ,
        {"EB_ALFRED_X_DISPLAYS": "1,77"},
        clear=False,
    ), patch.object(
        parallel_eval.subprocess,
        "Popen",
        fake_popen,
    ), patch.object(
        parallel_eval.time,
        "sleep",
        lambda *_: None,
    ):
        exit_codes = parallel_eval.launch_workers(
            2,
            [[1], [2]],
            _config(),
            "common_sense",
        )

    assert exit_codes == {0: 0, 1: 0}
    assert [
        env["EB_ALFRED_X_DISPLAY"]
        for env in environments
    ] == ["1", "77"]
    assert [env["DISPLAY"] for env in environments] == [":1", ":77"]


def test_launch_workers_rejects_shared_or_missing_display_slots():
    with patch.dict(
        os.environ,
        {"EB_ALFRED_X_DISPLAYS": "1,1"},
        clear=False,
    ):
        try:
            parallel_eval.launch_workers(
                2,
                [[1], [2]],
                _config(),
                "common_sense",
            )
        except ValueError as exc:
            assert "one unique X display" in str(exc)
        else:
            raise AssertionError("duplicate X displays must be rejected")
