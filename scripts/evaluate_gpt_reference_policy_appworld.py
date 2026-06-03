#!/usr/bin/env python3
"""Evaluate an LLM reference policy on AppWorld and save trajectories.

This is the environment-level success-rate evaluator for Step A (reference
policy rollout) on AppWorld.  It parallels
``evaluate_gpt_reference_policy_alfworld.py`` but uses the AppWorld Ray-actor
environment and code-generation prompts.

This script is fully self-contained: it does not depend on any other files
in the MemCompiler project.  The only external package required beyond the
AppWorld environment itself is ``numpy``.

Output trajectory JSONL is compatible with
``generate_distill_from_reference_policy.py``.

Prerequisites:
    1. AppWorld services must be running and their ports listed in
       ``appworld_ports.ports`` (one port per line).
    2. ``APPSWORLD_DATA`` env var or ``--appworld-data`` must point to the
       AppWorld dataset directory.
    3. ``pip install numpy`` in the AppWorld conda/venv environment.

Secrets are read from environment variables only:
``OPENAI_API_KEY`` (or ``--api-key-env``), and ``OPENAI_BASE_URL``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# ═══════════════════════════════════════════════════════════════════════════════
# Inline: AppWorld prompt templates (from agent_system.environments.prompts.appworld)
# ═══════════════════════════════════════════════════════════════════════════════

APPWORLD_TEMPLATE_NO_HIS = """
I am your supervisor and you are a super intelligent AI Assistant whose job is to achieve my day-to-day tasks completely autonomously.

To do this, you will need to interact with app/s (e.g., spotify, venmo, etc) using their associated APIs on my behalf. For this you will undertake a *multi-step conversation* using a python REPL environment. That is, you will write the python code and the environment will execute it and show you the result, based on which, you will write python code for the next step and so on, until you've achieved the goal. This environment will let you interact with app/s using their associated APIs on my behalf.

Here are three key APIs that you need to know to get more information

# To get a list of apps that are available to you.
print(apis.api_docs.show_app_descriptions())

# To get the list of apis under any app listed above, e.g. supervisor
print(apis.api_docs.show_api_descriptions(app_name='supervisor'))

# To get the specification of a particular api, e.g. supervisor app's show_account_passwords
print(apis.api_docs.show_api_doc(app_name='supervisor', api_name='show_account_passwords'))

Each code execution will produce an output that you can use in subsequent calls. Using these APIs, you can now generate code, that the environment will execute, to solve the task.

-----------------------------
Here is an example:

My name is: supervisor_first_name supervisor_last_name. My personal email is supervisor_email and phone number is supervisor_phone_number.

Your task is: What is the password for my Spotify account?

Code 1:
print(apis.api_docs.show_app_descriptions())

Result 1: 
[
  {{
    "name": "api_docs",
    "description": "An app to search and explore API documentation."
  }},
  {{
    "name": "supervisor",
    "description": "An app to access supervisor's personal information, account credentials, addresses, payment cards, and manage the assigned task."
  }},
  ...
  {{
    "name": "spotify",
    "description": "A music streaming app to stream songs and manage song, album and playlist libraries."
  }},
  {{
    "name": "venmo",
    "description": "A social payment app to send, receive and request money to and from others."
  }},
  ...
]

Code 2:
print(apis.api_docs.show_api_descriptions(app_name='supervisor'))

Result 2:
[
  ...
  "show_account_passwords : Show your supervisor's account passwords."
  ...
]

Code 3:
print(apis.api_docs.show_api_doc(app_name='supervisor', api_name='show_account_passwords'))

Result 3:
{{
  'app_name': 'supervisor',
  'api_name': 'show_account_passwords',
  'path': '/account_passwords',
  'method': 'GET',
  'description': "Show your supervisor's app account passwords.",
  'parameters': [],
  'response_schemas': {{
    'success': [{{'account_name': 'string', 'password': 'string'}}],
    'failure': {{'message': 'string'}}
  }}
}}

Code 4:
print(apis.supervisor.show_account_passwords())

Result 4:
[
  {{
    "account_name": "spotify",
    "password": "dummy_spotify_pass"
  }},
  {{
    "account_name": "file_system",
    "password": "dummy_fs_pass"
  }},
  ...
]

Code 5:
# So the Spotify password is an entry in the `passwords` list with the account_name=spotify.
spotify_password = [account_password["account_name"] == "spotify" for account_password in passwords][0]["password"]
print(spotify_password)

Result 5:
dummy_spotify_pass

Code 6:
# When the task is completed, I need to call apis.supervisor.complete_task(). If there is an answer, I need to pass it as an argument `answer`. I will pass the spotify_password as an answer.
apis.supervisor.complete_task(answer=spotify_password)

Result 6:
Marked the active task complete.
-----------------------------

Key Instructions and Disclaimers:
1. The email addresses, access tokens and variables (e.g. spotify_password) in the example above were only for demonstration. Obtain the correct information by calling relevant APIs yourself.
2. Only generate valid code blocks, i.e., do not put them in ```...``` or add any extra formatting. Any thoughts should be put as code comments.
3. You can use the variables from the previous code blocks in the subsequent code blocks.
4. Write small chunks of code and only one chunk of code in every step. Make sure everything is working correctly before making any irreversible change.
5. The provided Python environment has access to its standard library. But modules and functions that have a risk of affecting the underlying OS, file system or process are disabled. You will get an error if do call them.
6. Any reference to a file system in the task instructions means the file system *app*, operable via given APIs, and not the actual file system the code is running on. So do not write code making calls to os-level modules and functions.
7. To interact with apps, only use the provided APIs, and not the corresponding Python packages. E.g., do NOT use `spotipy` for Spotify. Remember, the environment only has the standard library.
8. The provided API documentation has both the input arguments and the output JSON schemas. All calls to APIs and parsing its outputs must be as per this documentation.
9. For APIs that return results in "pages", make sure to consider all pages.
10. To obtain current date or time, use Python functions like `datetime.now()` or obtain it from the phone app. Do not rely on your existing knowledge of what the current date or time is.
11. For all temporal requests, use proper time boundaries, e.g., if I ask for something that happened yesterday, make sure to consider the time between 00:00:00 and 23:59:59. All requests are concerning a single, default (no) time zone.
12. Any reference to my friends, family or any other person or relation refers to the people in my phone's contacts list.
13. All my personal information, and information about my app account credentials, physical addresses and owned payment cards are stored in the "supervisor" app. You can access them via the APIs provided by the supervisor app.
14. The answers, when given, should be just entity or number, not full sentences, e.g., `answer=10` for "How many songs are in the Spotify queue?". When an answer is a number, it should be in numbers, not in words, e.g., "10" and not "ten".
15. You can also pass `status="fail"` in the complete_task API if you are sure you cannot solve it and want to exit.
16. Once you believe the task is complete, you MUST call `apis.supervisor.complete_task()` to finalize it. If the task requires an answer, provide it using the answer argument — for example, `apis.supervisor.complete_task(answer=<answer>)`. For tasks that do not require an answer, either omit the argument. The task will not end automatically — it will remain open until you explicitly make this call.

Using these APIs, now begin writing code cells step-by-step to solve the actual task:

My name is: {supervisor_first_name} {supervisor_last_name}. My personal email is {supervisor_email} and phone number is {supervisor_phone_number}.

Your task is: {task_description}

Now it's your turn to generate code to solve the task.
You should first reason step-by-step about which APIs to call, what arguments to use, and how to build your code block to complete the task. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you present the solution code body within <code> </code> tags.
"""

APPWORLD_TEMPLATE = """
I am your supervisor and you are a super intelligent AI Assistant whose job is to achieve my day-to-day tasks completely autonomously.

To do this, you will need to interact with app/s (e.g., spotify, venmo, etc) using their associated APIs on my behalf. For this you will undertake a *multi-step conversation* using a python REPL environment. That is, you will write the python code and the environment will execute it and show you the result, based on which, you will write python code for the next step and so on, until you've achieved the goal. This environment will let you interact with app/s using their associated APIs on my behalf.

Here are three key APIs that you need to know to get more information

# To get a list of apps that are available to you.
print(apis.api_docs.show_app_descriptions())

# To get the list of apis under any app listed above, e.g. supervisor
print(apis.api_docs.show_api_descriptions(app_name='supervisor'))

# To get the specification of a particular api, e.g. supervisor app's show_account_passwords
print(apis.api_docs.show_api_doc(app_name='supervisor', api_name='show_account_passwords'))

Each code execution will produce an output that you can use in subsequent calls. Using these APIs, you can now generate code, that the environment will execute, to solve the task.

-----------------------------
Here is an example:

My name is: supervisor_first_name supervisor_last_name. My personal email is supervisor_email and phone number is supervisor_phone_number.

Your task is: What is the password for my Spotify account?

Code 1:
print(apis.api_docs.show_app_descriptions())

Result 1: 
[
  {{
    "name": "api_docs",
    "description": "An app to search and explore API documentation."
  }},
  {{
    "name": "supervisor",
    "description": "An app to access supervisor's personal information, account credentials, addresses, payment cards, and manage the assigned task."
  }},
  ...
  {{
    "name": "spotify",
    "description": "A music streaming app to stream songs and manage song, album and playlist libraries."
  }},
  {{
    "name": "venmo",
    "description": "A social payment app to send, receive and request money to and from others."
  }},
  ...
]

Code 2:
print(apis.api_docs.show_api_descriptions(app_name='supervisor'))

Result 2:
[
  ...
  "show_account_passwords : Show your supervisor's account passwords."
  ...
]

Code 3:
print(apis.api_docs.show_api_doc(app_name='supervisor', api_name='show_account_passwords'))

Result 3:
{{
  'app_name': 'supervisor',
  'api_name': 'show_account_passwords',
  'path': '/account_passwords',
  'method': 'GET',
  'description': "Show your supervisor's app account passwords.",
  'parameters': [],
  'response_schemas': {{
    'success': [{{'account_name': 'string', 'password': 'string'}}],
    'failure': {{'message': 'string'}}
  }}
}}

Code 4:
print(apis.supervisor.show_account_passwords())

Result 4:
[
  {{
    "account_name": "spotify",
    "password": "dummy_spotify_pass"
  }},
  {{
    "account_name": "file_system",
    "password": "dummy_fs_pass"
  }},
  ...
]

Code 5:
# So the Spotify password is an entry in the `passwords` list with the account_name=spotify.
spotify_password = [account_password["account_name"] == "spotify" for account_password in passwords][0]["password"]
print(spotify_password)

Result 5:
dummy_spotify_pass

Code 6:
# When the task is completed, I need to call apis.supervisor.complete_task(). If there is an answer, I need to pass it as an argument `answer`. I will pass the spotify_password as an answer.
apis.supervisor.complete_task(answer=spotify_password)

Result 6:
Marked the active task complete.
-----------------------------

Key Instructions and Disclaimers:
1. The email addresses, access tokens and variables (e.g. spotify_password) in the example above were only for demonstration. Obtain the correct information by calling relevant APIs yourself.
2. Only generate valid code blocks, i.e., do not put them in ```...``` or add any extra formatting. Any thoughts should be put as code comments.
3. You can use the variables from the previous code blocks in the subsequent code blocks.
4. Write small chunks of code and only one chunk of code in every step. Make sure everything is working correctly before making any irreversible change.
5. The provided Python environment has access to its standard library. But modules and functions that have a risk of affecting the underlying OS, file system or process are disabled. You will get an error if do call them.
6. Any reference to a file system in the task instructions means the file system *app*, operable via given APIs, and not the actual file system the code is running on. So do not write code making calls to os-level modules and functions.
7. To interact with apps, only use the provided APIs, and not the corresponding Python packages. E.g., do NOT use `spotipy` for Spotify. Remember, the environment only has the standard library.
8. The provided API documentation has both the input arguments and the output JSON schemas. All calls to APIs and parsing its outputs must be as per this documentation.
9. For APIs that return results in "pages", make sure to consider all pages.
10. To obtain current date or time, use Python functions like `datetime.now()` or obtain it from the phone app. Do not rely on your existing knowledge of what the current date or time is.
11. For all temporal requests, use proper time boundaries, e.g., if I ask for something that happened yesterday, make sure to consider the time between 00:00:00 and 23:59:59. All requests are concerning a single, default (no) time zone.
12. Any reference to my friends, family or any other person or relation refers to the people in my phone's contacts list.
13. All my personal information, and information about my app account credentials, physical addresses and owned payment cards are stored in the "supervisor" app. You can access them via the APIs provided by the supervisor app.
14. The answers, when given, should be just entity or number, not full sentences, e.g., `answer=10` for "How many songs are in the Spotify queue?". When an answer is a number, it should be in numbers, not in words, e.g., "10" and not "ten".
15. You can also pass `status="fail"` in the complete_task API if you are sure you cannot solve it and want to exit.
16. Once you believe the task is complete, you MUST call `apis.supervisor.complete_task()` to finalize it. If the task requires an answer, provide it using the answer argument — for example, `apis.supervisor.complete_task(answer=<answer>)`. For tasks that do not require an answer, either omit the argument. The task will not end automatically — it will remain open until you explicitly make this call.

Using these APIs, now begin writing code cells step-by-step to solve the actual task:

My name is: {supervisor_first_name} {supervisor_last_name}. My personal email is {supervisor_email} and phone number is {supervisor_phone_number}.

Your task is: {task_description}

Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} codes you generated and the corresponding environment return: 
{action_history}

Now you are at step {current_step} and it's your turn to generate code for this step.
First, you MUST carefully reflect on the history of interactions and the most recent error messages. Then, reason about what should be done next, which APIs to call, what arguments to use, and how to build your code block to complete the task. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reflexion and reasoning, you present the solution code body within <code> </code> tags.
"""


# ═══════════════════════════════════════════════════════════════════════════════
# Inline: OpenAI-compatible chat client (stdlib-only, no openai pip dependency)
# ═══════════════════════════════════════════════════════════════════════════════

class SimpleChatClient:
    """Minimal OpenAI-compatible chat client using only stdlib."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 120.0,
        max_retries: int = 4,
        retry_sleep: float = 2.0,
        json_mode: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep
        self.json_mode = json_mode

    def chat(self, messages: Sequence[Mapping[str, str]], temperature: float = 0.0) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        last_error: Optional[BaseException] = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read().decode("utf-8")
                data = json.loads(raw)
                return data["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    detail = ""
                last_error = RuntimeError(f"HTTP {exc.code} {exc.reason}: {detail[:2000]}")
                if 400 <= exc.code < 500 and exc.code != 429:
                    break
                if attempt >= self.max_retries:
                    break
                sleep_s = self.retry_sleep * (2 ** attempt) + random.random()
                time.sleep(sleep_s)
            except (
                urllib.error.URLError,
                OSError,
                TimeoutError,
                ConnectionError,
            ) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                sleep_s = self.retry_sleep * (2 ** attempt) + random.random()
                time.sleep(sleep_s)
        raise RuntimeError(f"Chat API failed after {self.max_retries + 1} attempts") from last_error


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

DATASETS = ["train", "dev", "test_normal", "test_challenge"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Roll out an LLM reference policy in AppWorld and report success rate.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--appworld-data",
        default=os.environ.get("APPSWORLD_DATA", os.path.expanduser("~/.cache/appworld")),
    )
    parser.add_argument("--dataset", default="train", choices=DATASETS)
    parser.add_argument("--env-num", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--run-full-split", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--start-server-id", type=int, default=0)
    parser.add_argument("--port-file", default=os.environ.get("APPWORLD_PORT_FILE", "appworld_ports.ports"))
    parser.add_argument("--num-cpus-per-worker", type=float, default=0.1)

    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "deepseek-chat"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com/v1"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--api-concurrency", type=int, default=32)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--skip-api-preflight", action="store_true")

    parser.add_argument("--trajectory-out", type=Path,
                        default=Path("data/memcompiler/reference_policy_appworld_train.jsonl"))
    parser.add_argument("--metrics-out", type=Path,
                        default=Path("logs/memcompiler/reference_policy_appworld_train_metrics.json"))
    parser.add_argument("--partial-out", type=Path, default=None)
    parser.add_argument("--partial-metrics-out", type=Path, default=None)
    parser.add_argument("--progress-save-every-steps", type=int, default=1)
    parser.add_argument("--save-all", action="store_true")
    parser.add_argument("--print-every", type=int, default=1)
    return parser.parse_args()


# ── I/O helpers ──────────────────────────────────────────────────────────────

def write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def write_json(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def default_partial_path(p: Path, suffix: str) -> Path:
    if p.suffix:
        return p.with_name(f"{p.stem}.partial{suffix}")
    return p.with_name(f"{p.name}.partial{suffix}")


def select_saved_trajectories(
    args: argparse.Namespace, trajectories: Sequence[Mapping[str, Any]]
) -> List[Mapping[str, Any]]:
    if args.save_all:
        return list(trajectories)
    return [t for t in trajectories if t.get("won")]


# ── LLM policy ──────────────────────────────────────────────────────────────

def build_policy_messages(prompt: str) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a strong AppWorld reference task policy. "
                "You write Python code to interact with apps via their APIs. "
                "Your final answer MUST contain exactly one <think>...</think> "
                "reasoning block followed by exactly one <code>...</code> "
                "code block. Do not use markdown fences."
            ),
        },
        {"role": "user", "content": prompt},
    ]


def extract_code(model_output: str) -> Tuple[str, bool]:
    match = re.search(
        r"<code>\s*(.*?)\s*</code>", model_output, flags=re.IGNORECASE | re.DOTALL
    )
    if match:
        return match.group(1).strip(), True
    return model_output.strip(), False


class ReferencePolicy:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.client: Optional[SimpleChatClient] = None
        if not args.mock:
            api_key = args.api_key or os.environ.get(args.api_key_env, "EMPTY")
            self.client = SimpleChatClient(
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                timeout=args.timeout,
                max_retries=args.max_retries,
                retry_sleep=args.retry_sleep,
                json_mode=False,
            )

    def act(self, prompt: str) -> Dict[str, Any]:
        if self.args.mock or self.client is None:
            code = "print(apis.api_docs.show_app_descriptions())\n# mock: fallback step\n"
            return {
                "model_output": f"<think>mock</think>\n<code>{code}</code>",
                "code": code,
                "raw_action": code,
                "valid_code_tag": True,
            }
        output = self.client.chat(build_policy_messages(prompt), temperature=self.args.temperature)
        code, valid = extract_code(output)
        return {
            "model_output": output,
            "code": code,
            "raw_action": code,
            "valid_code_tag": valid,
        }

    def preflight(self) -> None:
        if self.args.mock or self.client is None:
            return
        self.client.chat(
            [
                {"role": "system", "content": "Return exactly <think>ok</think><code>print('ok')</code>."},
                {"role": "user", "content": "Write code to print ok."},
            ],
            temperature=0.0,
        )


# ── Env helpers ─────────────────────────────────────────────────────────────

def _import_appworld_envs():
    """Import the AppWorld envs module directly by file path, bypassing
    agent_system.environments.__init__.py which pulls in ``torch``."""
    envs_path = (
        Path(__file__).resolve().parents[1]
        / "agent_system" / "environments" / "env_package" / "appworld" / "envs.py"
    )
    spec = spec_from_file_location("appworld_envs", str(envs_path))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_appworld_envs_batch(
    args: argparse.Namespace,
    batch_start: int,
    env_num: int,
) -> Any:
    envs_mod = _import_appworld_envs()
    all_ports = envs_mod.load_available_ports(args.port_file)
    start_port_idx = args.start_server_id
    if start_port_idx + env_num > len(all_ports):
        raise RuntimeError(
            f"Not enough ports: need {start_port_idx + env_num}, have {len(all_ports)}"
        )

    return envs_mod.AppWorldEnvs(
        dataset_name=args.dataset,
        max_interactions=args.max_steps,
        seed=args.seed,
        env_num=env_num,
        group_n=1,
        start_server_id=start_port_idx,
        resources_per_worker={"num_cpus": args.num_cpus_per_worker},
    )


def build_step_prompt(
    task: str,
    supervisor: Dict[str, str],
    action_history: str,
    step_count: int,
    history_length: int,
) -> str:
    if not action_history:
        return APPWORLD_TEMPLATE_NO_HIS.format(
            supervisor_first_name=supervisor["first_name"],
            supervisor_last_name=supervisor["last_name"],
            supervisor_email=supervisor["email"],
            supervisor_phone_number=supervisor["phone_number"],
            task_description=task,
        )
    valid_len = min(history_length, step_count)
    return APPWORLD_TEMPLATE.format(
        supervisor_first_name=supervisor["first_name"],
        supervisor_last_name=supervisor["last_name"],
        supervisor_email=supervisor["email"],
        supervisor_phone_number=supervisor["phone_number"],
        task_description=task,
        step_count=step_count,
        history_length=valid_len,
        action_history=action_history.strip(),
        current_step=step_count + 1,
        current_observation="",
    )


# ── Metrics ─────────────────────────────────────────────────────────────────

def summarize(wins: Sequence[float], valid_tag_flags: Sequence[float]) -> Dict[str, Any]:
    wins_arr = np.asarray(wins, dtype=np.float32)
    return {
        "episodes": int(len(wins)),
        "success_rate": float(wins_arr.mean()) if len(wins_arr) else 0.0,
        "valid_code_tag_rate": float(np.mean(valid_tag_flags)) if valid_tag_flags else 0.0,
    }


# ── Main ────────────────────────────────────────────────────────────────────

def main() -> int:
    args = parse_args()

    appworld_data = Path(args.appworld_data).expanduser().resolve()
    if not appworld_data.exists():
        print(f"AppWorld data not found: {appworld_data}", file=sys.stderr)
        return 2

    os.environ["APPSWORLD_DATA"] = str(appworld_data)
    os.environ["APPWORLD_ROOT"] = str(appworld_data)

    if (
        args.api_key is None
        and not os.environ.get(args.api_key_env)
        and "localhost" not in args.base_url
        and "127.0.0.1" not in args.base_url
    ):
        print(f"Missing API key env var: {args.api_key_env}", file=sys.stderr)
        return 1

    envs_mod = _import_appworld_envs()

    all_task_ids = envs_mod.load_task_ids(args.dataset)
    print(f"Loaded {len(all_task_ids)} task IDs from dataset={args.dataset}")

    policy = ReferencePolicy(args)
    if not args.skip_api_preflight:
        policy.preflight()

    partial_out = args.partial_out or default_partial_path(args.trajectory_out, ".jsonl")
    partial_metrics_out = args.partial_metrics_out or default_partial_path(args.metrics_out, ".json")

    completed_task_ids: set = set()
    all_trajectories: List[Dict[str, Any]] = []
    all_valid_tag_flags: List[float] = []

    if partial_out.exists():
        try:
            for traj in load_jsonl(partial_out):
                all_trajectories.append(traj)
                tid = traj.get("task_id", "")
                if tid:
                    completed_task_ids.add(tid)
                if traj.get("finished") and traj.get("won"):
                    all_valid_tag_flags.append(1.0)
                if not traj.get("finished"):
                    all_valid_tag_flags.append(
                        float(bool(traj.get("valid_code_tag", False)))
                        if not traj.get("won") else 0.5
                    )
            print(f"Resumed from partial: {len(all_trajectories)} trajectories, "
                  f"{len(completed_task_ids)} unique tasks already done")
        except Exception:
            pass

    batch_span = max(1, int(args.env_num))
    if args.run_full_split:
        all_batch_offsets = list(range(0, len(all_task_ids), batch_span))
        batch_offsets = []
        for offset in all_batch_offsets:
            batch_tids = set(all_task_ids[offset : offset + batch_span])
            if batch_tids.issubset(completed_task_ids):
                continue
            batch_offsets.append(offset)
        if not batch_offsets:
            print("All batches already completed! Skipping run loop, computing final metrics...")
        elif len(batch_offsets) < len(all_batch_offsets):
            print(f"Skipping {len(all_batch_offsets) - len(batch_offsets)} already-completed batches")
    else:
        batch_offsets = [0]

    print(f"APPWORLD_DATA={appworld_data}")
    print(f"Evaluating model={args.model}, base_url={args.base_url}, dataset={args.dataset}")
    print(f"API concurrency={args.api_concurrency}, progress_save_every_steps={args.progress_save_every_steps}")
    print(f"Full split={args.run_full_split}, total_tasks={len(all_task_ids)}, "
          f"batch_span={batch_span}, batches={len(batch_offsets)}")

    executor: Optional[ThreadPoolExecutor] = None
    if not args.mock and args.api_concurrency > 1:
        executor = ThreadPoolExecutor(max_workers=args.api_concurrency, thread_name_prefix="appworld-api")

    start_time = time.time()

    try:
        for batch_idx, batch_start in enumerate(batch_offsets, start=1):
            batch_task_ids = all_task_ids[batch_start : batch_start + batch_span]
            env_count = len(batch_task_ids)

            envs = build_appworld_envs_batch(args, batch_start, env_count)
            obs, infos = envs.reset()
            supervisors = [info["supervisor"] for info in infos]

            done = [False] * env_count
            wins = [0.0] * env_count
            valid_tag_flags: List[float] = []
            trajectories: List[Dict[str, Any]] = []
            history_buffers: List[List[str]] = [[""] for _ in range(env_count)]

            for env_idx in range(env_count):
                trajectories.append({
                    "trajectory_id": f"{args.dataset}_game{batch_start + env_idx}",
                    "goal": obs[env_idx],
                    "split": args.dataset,
                    "game_index": batch_start + env_idx,
                    "task_id": batch_task_ids[env_idx],
                    "task_type": "appworld",
                    "steps": [],
                    "won": False,
                })

            print(f"batch {batch_idx}/{len(batch_offsets)}: start={batch_start}, envs={env_count}")

            for step_idx in range(args.max_steps):
                if all(done):
                    break

                prompts: List[str] = []
                for env_idx in range(env_count):
                    if done[env_idx]:
                        prompts.append("done")
                        continue
                    history_text = "\n".join(h for h in history_buffers[env_idx] if h and h.strip())
                    prompt = build_step_prompt(
                        task=obs[env_idx],
                        supervisor=supervisors[env_idx],
                        action_history=history_text,
                        step_count=len(trajectories[env_idx]["steps"]),
                        history_length=10,
                    )
                    prompts.append(prompt)

                step_policy_records: List[Optional[Dict[str, Any]]] = [None] * env_count
                jobs = [(env_idx, prompts[env_idx]) for env_idx in range(env_count) if not done[env_idx]]

                def run_policy(job: Tuple[int, str]) -> Tuple[int, Dict[str, Any]]:
                    env_i, p = job
                    return env_i, policy.act(p)

                if executor is None:
                    for job in jobs:
                        env_i, rec = run_policy(job)
                        step_policy_records[env_i] = rec
                else:
                    for env_i, rec in executor.map(run_policy, jobs):
                        step_policy_records[env_i] = rec

                actions = []
                for env_idx in range(env_count):
                    pr = step_policy_records[env_idx]
                    if pr is None:
                        code = "print('skip')"
                        step_policy_records[env_idx] = {
                            "model_output": f"<think>done</think>\n<code>{code}</code>",
                            "code": code, "raw_action": code, "valid_code_tag": True,
                        }
                        pr = step_policy_records[env_idx]
                    actions.append(pr["code"])

                next_obs, rewards, dones_list, infos = envs.step(actions)

                for env_idx in range(env_count):
                    if done[env_idx]:
                        continue
                    pr = step_policy_records[env_idx]
                    valid = 1.0 if pr.get("valid_code_tag", False) else 0.0
                    valid_tag_flags.append(valid)
                    step_done = bool(dones_list[env_idx])
                    won = bool(infos[env_idx].get("won", False)) if step_done else False
                    step_result = next_obs[env_idx]

                    if step_result:
                        history_buffers[env_idx].append(
                            f"Code {step_idx + 1}:\n{pr['code']}\n\n"
                            f"Result {step_idx + 1}:\n{step_result}\n"
                        )

                    trajectories[env_idx]["steps"].append({
                        "observation": obs[env_idx],
                        "prompt": prompts[env_idx],
                        "action": pr["code"],
                        "raw_action": pr["raw_action"],
                        "model_output": pr["model_output"],
                        "result": step_result,
                        "reward": float(rewards[env_idx]),
                        "done": step_done,
                        "won": won,
                        "valid_code_tag": bool(pr.get("valid_code_tag")),
                        "step_idx": step_idx,
                    })

                    if step_done:
                        done[env_idx] = True
                        wins[env_idx] = 1.0 if won else 0.0
                        trajectories[env_idx]["won"] = won
                        trajectories[env_idx]["num_steps"] = len(trajectories[env_idx]["steps"])

                batch_metrics = summarize(wins, valid_tag_flags)
                batch_metrics["done_rate"] = float(np.mean(done))
                batch_metrics["step"] = step_idx + 1
                batch_metrics["elapsed_sec"] = time.time() - start_time
                batch_metrics["batch_index"] = batch_idx

                if args.progress_save_every_steps > 0 and (step_idx + 1) % args.progress_save_every_steps == 0:
                    for env_idx in range(env_count):
                        if "num_steps" not in trajectories[env_idx]:
                            trajectories[env_idx]["num_steps"] = len(trajectories[env_idx]["steps"])
                        trajectories[env_idx]["finished"] = bool(done[env_idx])
                    progress_metrics = dict(batch_metrics)
                    progress_metrics.update({
                        "done_count": int(sum(done)),
                        "model": args.model, "base_url": args.base_url,
                        "dataset": args.dataset, "env_num": args.env_num,
                        "max_steps": args.max_steps, "batch_start": batch_start,
                    })
                    saved_sofar = select_saved_trajectories(args, [*all_trajectories, *trajectories])
                    write_jsonl(args.trajectory_out, saved_sofar)
                    write_json(args.metrics_out, progress_metrics)
                    write_jsonl(partial_out, [*all_trajectories, *trajectories])
                    write_json(partial_metrics_out, progress_metrics)

                if (step_idx + 1) % max(1, args.print_every) == 0:
                    cum_done = sum(1 for t in [*all_trajectories, *trajectories] if t.get("finished"))
                    cum_total = len(all_trajectories) + len(trajectories)
                    print(f"batch {batch_idx}/{len(batch_offsets)} step {step_idx + 1}/{args.max_steps}: "
                          f"done={cum_done}/{cum_total}, "
                          f"success={batch_metrics['success_rate']:.4f}, "
                          f"valid_tag={batch_metrics['valid_code_tag_rate']:.4f}")

                obs = next_obs

            for env_idx in range(env_count):
                if "num_steps" not in trajectories[env_idx]:
                    trajectories[env_idx]["num_steps"] = len(trajectories[env_idx]["steps"])
                trajectories[env_idx]["finished"] = bool(done[env_idx])

            all_valid_tag_flags.extend(valid_tag_flags)
            all_trajectories.extend(trajectories)
            envs.close()

    finally:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    all_wins = [float(bool(t.get("won", False))) for t in all_trajectories]
    final_metrics = summarize(all_wins, all_valid_tag_flags)
    final_metrics.update({
        "done_rate": float(np.mean([float(bool(t.get("finished", False))) for t in all_trajectories]))
        if all_trajectories else 0.0,
        "elapsed_sec": time.time() - start_time,
        "model": args.model,
        "base_url": args.base_url,
        "dataset": args.dataset,
        "env_num": args.env_num,
        "max_steps": args.max_steps,
        "dataset_name": args.trajectory_out.stem,
        "run_full_split": args.run_full_split,
        "total_tasks": len(all_task_ids),
        "evaluated_tasks": len(all_trajectories),
        "batch_span": batch_span,
        "num_batches": len(batch_offsets),
    })

    saved = select_saved_trajectories(args, all_trajectories)
    write_jsonl(args.trajectory_out, saved)
    write_json(args.metrics_out, final_metrics)
    write_jsonl(partial_out, all_trajectories)
    write_json(partial_metrics_out, final_metrics)

    success_rate = final_metrics.get("success_rate", 0.0)
    episodes = final_metrics.get("episodes", 0)
    valid_rate = final_metrics.get("valid_code_tag_rate", 0.0)
    print("=" * 60)
    print(f"REFERENCE POLICY SUCCESS RATE: {success_rate:.4f}  ({success_rate * 100:.1f}%)")
    print(f"  episodes:             {episodes}")
    print(f"  valid code tag rate:  {valid_rate:.4f}  ({valid_rate * 100:.1f}%)")
    print(f"  elapsed:              {time.time() - start_time:.1f}s")
    print("=" * 60)
    print(json.dumps(final_metrics, ensure_ascii=False, indent=2))
    print(f"saved trajectories: {len(saved)} -> {args.trajectory_out}")
    print(f"saved metrics: {args.metrics_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
