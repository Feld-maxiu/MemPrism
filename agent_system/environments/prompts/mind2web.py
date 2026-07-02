# Copyright 2026 AgentOCR Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from typing import Iterable, List, Mapping


SOLVER_SYSTEM_PROMPT = (
    "You are an intelligent agent in a web browsing environment. "
    "Your goal is to complete the user's web task step by step.\n\n"
    "At each step, you will receive a compact interactive page snapshot. "
    "Each actionable element is identified by a ref like [ref=e12]. "
    "You must choose actions only from the refs that appear in the current observation.\n\n"
    "You MUST first reason inside <reasoning> and </reasoning> tags. "
    "Then output exactly one JSON action inside <action> and </action> tags.\n\n"
    "Allowed operations:\n"
    '- CLICK: {\"op\":\"CLICK\",\"ref\":\"e12\"}\n'
    '- TYPE: {\"op\":\"TYPE\",\"ref\":\"e7\",\"value\":\"text to type\"}\n'
    '- SELECT: {\"op\":\"SELECT\",\"ref\":\"e9\",\"value\":\"option text\"}\n\n'
    "Do not invent refs. Do not output multiple actions. "
    "If the page contains many options, pick the single best next action."
)

DEFAULT_ACTION_SCHEMA = (
    '{"op":"CLICK","ref":"e12","value":null}\n'
    '{"op":"TYPE","ref":"e7","value":"text to type"}\n'
    '{"op":"SELECT","ref":"e9","value":"option text"}'
)


def _normalize_previous_actions(previous_actions: Iterable[str]) -> str:
    items = [str(item).strip() for item in previous_actions if str(item).strip()]
    if not items:
        return "(none)"
    return "\n".join(items)


def format_step_observation(
    task_description: str,
    current_observation: str,
    previous_actions: Iterable[str],
    action_schema: str = DEFAULT_ACTION_SCHEMA,
    html_field: str = "",
    step_idx: int = 0,
) -> str:
    return (
        f"\n\n[Step {int(step_idx)}]\n"
        f"Current task:\n{str(task_description or '').strip() or 'Unknown task'}\n\n"
        f"Current page snapshot (source={str(html_field or 'unknown').strip() or 'unknown'}):\n"
        f"{str(current_observation or '').strip()}\n\n"
        "Previous actions:\n"
        f"{_normalize_previous_actions(previous_actions)}\n\n"
        "Action format:\n"
        f"{str(action_schema or DEFAULT_ACTION_SCHEMA).strip()}\n"
    ).strip()


def build_mind2web_messages(
    task_description: str,
    current_observation: str,
    previous_actions: Iterable[str],
    action_schema: str = DEFAULT_ACTION_SCHEMA,
    html_field: str = "",
    step_idx: int = 0,
) -> List[dict[str, str]]:
    return [
        {"role": "system", "content": SOLVER_SYSTEM_PROMPT},
        {"role": "user", "content": f"Your task is to: {str(task_description or '').strip()}"},
        {
            "role": "user",
            "content": format_step_observation(
                task_description=task_description,
                current_observation=current_observation,
                previous_actions=previous_actions,
                action_schema=action_schema,
                html_field=html_field,
                step_idx=step_idx,
            ),
        },
    ]


def flatten_mind2web_messages(messages: Iterable[Mapping[str, str]]) -> str:
    chunks = []
    for message in messages:
        role = str(message.get("role") or "").strip()
        content = str(message.get("content") or "").strip()
        if not content:
            continue
        if role:
            chunks.append(f"[{role}]\n{content}")
        else:
            chunks.append(content)
    return "\n\n".join(chunks).strip()
