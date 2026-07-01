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

MIND2WEB_TEMPLATE_NO_HIS = """
You are an expert autonomous agent operating in an offline replay web environment.
Your task is to: {task_description}. Your current compact page snapshot is:
{current_observation}

You must choose exactly one action using this JSON schema:
{{"op":"CLICK|TYPE|SELECT","ref":"eN","value":null|string}}

The `ref` must be one of the handles shown in the compact page snapshot.
Put all reasoning inside <think>...</think>.
Put the final JSON action inside <action>...</action>.
"""

MIND2WEB_TEMPLATE = """
You are an expert autonomous agent operating in an offline replay web environment.
Your task is to: {task_description}. Prior to this step, you have already taken {step_count}
step(s). Below are the most recent {history_length} observations and the corresponding
actions you took: {action_history}

You are now at step {current_step} and your current compact page snapshot is:
{current_observation}

You must choose exactly one action using this JSON schema:
{{"op":"CLICK|TYPE|SELECT","ref":"eN","value":null|string}}

The `ref` must be one of the handles shown in the compact page snapshot.
Put all reasoning inside <think>...</think>.
Put the final JSON action inside <action>...</action>.
"""


def build_mind2web_prompt(
    task_description: str,
    current_observation: str,
    action_history: str = "",
    step_count: int = 0,
    history_length: int = 0,
    current_step: int = 1,
    include_history: bool = False,
) -> str:
    if include_history:
        return MIND2WEB_TEMPLATE.format(
            task_description=task_description,
            step_count=step_count,
            history_length=history_length,
            action_history=action_history,
            current_step=current_step,
            current_observation=current_observation,
        ).strip()
    return MIND2WEB_TEMPLATE_NO_HIS.format(
        task_description=task_description,
        current_observation=current_observation,
    ).strip()
