# Copyright 2025 Nanyang Technological University (NTU), Singapore
# Copyright 2025 verl-agent (GiGPO) Team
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

from typing import List, Tuple, Dict, Union, Any, Optional
from collections import defaultdict
import torch
import numpy as np
from functools import partial
import os
from agent_system.environments.prompts import *
from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.memory import SimpleMemory, SearchMemory
from omegaconf import OmegaConf
import time

def parse_gamefile(infos):
    gamefile = []
    for info in infos:
        if 'extra.gamefile' in info:
            gamefile.append(info['extra.gamefile'])
        else:
            gamefile.append(None)
    return gamefile

def set_gamefile(infos, gamefile):
    for i in range(len(infos)):
        if 'extra.gamefile' in infos[i]:
            infos[i]['extra.gamefile'] = gamefile[i]
        else:
            infos[i]['extra.gamefile'] = None
    return infos


class SearchEnvironmentManager(EnvironmentManagerBase):
    """
    EnvironmentManager for SearchEnv.
    """
    def __init__(self, envs, projection_f, config):
        self.memory = SearchMemory()
        super().__init__(envs, projection_f, config)
        self.template_no_his = SEARCH_TEMPLATE_NO_HIS
        self.template = SEARCH_TEMPLATE

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = obs

        self.memory.reset(batch_size=len(obs))
        self.active_masks = [True] * len(obs)

        full_text_obs, trajectory_images = self.build_text_obs(obs, init=True)
        observations = {
            "text": full_text_obs,
            "image": trajectory_images,
            "anchor": obs.copy()
        }

        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)

        next_obs, rewards, dones, infos = self.envs.step(actions)
        self.memory.store({
            "search": actions,
            "information": next_obs,
        })

        for i, done in enumerate(dones):
            if done:
                self.active_masks[i] = False

        full_text_obs, trajectory_images = self.build_text_obs(next_obs)
        next_observations = {
            "text": full_text_obs,
            "image": trajectory_images,
            "anchor": next_obs.copy()
        }

        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def build_text_obs(
        self,
        text_obs: List[str],
        compression_factors: Optional[List[float]] = None,
        init: bool = False
    ) -> Tuple[List[str], Optional[List]]:
        postprocess_text_obs = []
        trajectory_images = None
        memory_contexts, valid_lens = None, None

        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                self.config.env.history_length,
                obs_key="information",
                action_key="search"
            )

        for i in range(len(text_obs)):
            if init or self.config.env.history_length <= 0:
                obs_i = self.template_no_his.format(
                    task_description=self.tasks[i]
                )
            else:
                obs_i = self.template.format(
                    task_description=self.tasks[i],
                    memory_context=memory_contexts[i],
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i] if valid_lens else len(self.memory[i]),
                    compression_factor=1.0,
                )
            postprocess_text_obs.append(obs_i)

        return postprocess_text_obs, trajectory_images


    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        # Find the last entry with active masks
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                
                data_source = info.get("data_source")
                success[f"{data_source}_success_rate"].append(won_value)
                return  # Exit after finding the first active mask
            

class AlfWorldEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
        self.template_no_his = ALFWORLD_TEMPLATE_NO_HIS
        self.template = ALFWORLD_TEMPLATE
    
    def reset(self, kwargs):
        text_obs, image_obs, infos = self.envs.reset()
        self.gamefile = parse_gamefile(infos)
        # initialize the history buffer
        self.memory.reset(batch_size = len(text_obs))
        self.tasks = []
        self.pre_text_obs = text_obs
        self.extract_task(text_obs)

        self.active_masks = [True] * len(text_obs)

        full_text_obs, trajectory_images = self.build_text_obs(text_obs, self.envs.get_admissible_commands, init=True)
        return {'text': full_text_obs, 'image': trajectory_images, 'anchor': text_obs}, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions, self.envs.get_admissible_commands)

        text_obs, image_obs, rewards, dones, infos = self.envs.step(actions)
        previous_obs = self.pre_text_obs
        self.pre_text_obs = text_obs

        for i, action in enumerate(actions):
            self.memory.store_item(i, {'text_obs': previous_obs[i], 'action': action, 'result': text_obs[i]})

        for i, done in enumerate(dones):
            if done:
                self.active_masks[i] = False

        rewards = to_numpy(rewards)

        full_text_obs, trajectory_images = self.build_text_obs(text_obs, self.envs.get_admissible_commands)
        if infos[0].get("extra.gamefile") is None:
            infos = set_gamefile(infos, self.gamefile)

        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

        next_observations = {'text': full_text_obs, 'image': trajectory_images, 'anchor': text_obs}
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos
    
    def extract_task(self, text_obs: List[str]):
        for obs in text_obs:
            task_start = obs.find('Your task is to: ')
            
            if task_start != -1:
                self.tasks.append(obs[task_start + len('Your task is to: '):].strip())
            else:
                raise ValueError("Task description not found in text observation.")
        

    def build_text_obs(self, text_obs: List[str], admissible_actions: List[List[str]], compression_factors: Optional[List[float]] = None, init: bool = False) -> Tuple[List[str], Optional[List]]:
        postprocess_text_obs = []
        trajectory_images = None
        memory_contexts, valid_lens = None, None

        for i in range(len(text_obs)):
            reformatted_admissible_actions = "\n ".join(f"'{s}'" for s in admissible_actions[i] if s != 'help')

            if init or len(self.memory[i]) == 0:
                obs = self.template_no_his.format(
                    task_description=self.tasks[i],
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions
                )
            else:
                history_limit = int(getattr(self.config.env, "history_length", 0))
                history_records = self.memory[i][-history_limit:] if history_limit > 0 else self.memory[i]
                history_chunks = []
                for hist_idx, record in enumerate(history_records, start=1):
                    prev_obs = str(record.get("text_obs", ""))
                    prev_action = str(record.get("action", ""))
                    prev_result = str(record.get("result", ""))
                    history_chunks.append(
                        f"Step {hist_idx}:\n"
                        f"observation: {prev_obs}\n"
                        f"action: {prev_action}\n"
                        f"result: {prev_result}"
                    )
                full_history = "\n\n".join(history_chunks) if history_chunks else "(no previous actions)"
                obs = self.template.format(
                    task_description=self.tasks[i],
                    step_count=len(history_records),
                    history_length=len(history_records),
                    action_history=full_history,
                    current_step=len(history_records) + 1,
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions,
                    compression_factor=1.0,
                )

            postprocess_text_obs.append(obs)
        return postprocess_text_obs, trajectory_images

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        # Find the last entry with active masks
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                
                # Process game file if it exists
                gamefile = info.get("extra.gamefile")
                if gamefile:
                    self._process_gamefile(gamefile, won_value, success)
                return  # Exit after finding the first active mask

    def _process_gamefile(self, gamefile, won_value, success):
        tasks = [
            "pick_and_place",
            "pick_two_obj_and_place",
            "look_at_obj_in_light",
            "pick_heat_then_place_in_recep",
            "pick_cool_then_place_in_recep",
            "pick_clean_then_place_in_recep",
        ]
        
        for task in tasks:
            if task in gamefile:
                success[f"{task}_success_rate"].append(won_value)
                break


class SokobanEnvironmentManager(EnvironmentManagerBase):
    ACTION_LOOKUP = {
        0: "Still",
        1: "Up",
        2: "Down",
        3: "Left",
        4: "Right",
    }
    def __init__(self, envs, projection_f, config):
        self.is_multi_modal = envs.mode == 'rgb_array'
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs):
        obs, infos = self.envs.reset()
        if self.is_multi_modal:
            obs = np.array(obs, obs[0].dtype)
            self.pre_text_obs = self.envs.render(mode='tiny_rgb_array')
            observations = {
                'text': self.build_text_obs(infos, init=True), 
                'image': obs,   
                'anchor': obs
            }
        else:
            self.pre_text_obs = obs
            observations = {
                'text': self.build_text_obs(infos, obs, init=True),
                'image': None,
                'anchor': obs
            }
        self.memory.reset(batch_size = len(infos))
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)

        next_obs, rewards, dones, infos = self.envs.step(actions)

        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

        self.memory.store({'text_obs': self.pre_text_obs, 'action': [self.ACTION_LOOKUP[act] for act in actions]})
        if self.is_multi_modal:
            next_obs = np.array(next_obs, next_obs[0].dtype)
            self.pre_text_obs = self.envs.render(mode='tiny_rgb_array')
            next_observations = {
                'text': self.build_text_obs(infos),  
                'image': next_obs,
                'anchor': next_obs 
            }
        else:
            self.pre_text_obs = next_obs
            next_observations = {
                'text': self.build_text_obs(infos, next_obs),  
                'image': None, 
                'anchor': next_obs 
            }

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def build_text_obs(self, infos, text_obs: List[str]=None, init: bool = False) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []

        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key="text_obs",
                    action_key="action")
            
        for i in range(len(infos)):
            if init or self.config.env.history_length <= 0:
                obs = SOKOBAN_VISUAL_TEMPLATE if self.is_multi_modal \
                 else SOKOBAN_TEMPLATE_NO_HIS.format(
                    current_observation=text_obs[i],
                )
            else:
                if self.is_multi_modal:
                    obs = SOKOBAN_VISUAL_TEMPLATE
                else:
                    obs = SOKOBAN_TEMPLATE.format(
                        step_count=len(self.memory[i]),
                        history_length=valid_lens[i],
                        action_history=memory_contexts[i],
                        current_step=len(self.memory[i]) + 1,
                        current_observation=text_obs[i],
                    )
            postprocess_text_obs.append(obs)

        return postprocess_text_obs


class GymCardEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        super().__init__(envs, projection_f, config)
    
    def reset(self, kwargs) -> Dict[str, Any]:
        obs, infos = self.envs.reset()
        # infos = [None] * self.envs.num_envs
        observations = {'text': self.build_text_obs(infos), 'image': obs, 'anchor': obs.copy()}
        
        return observations, infos

    def step(self, text_actions: List[str]):
        next_observations, rewards, dones, infos = super().step(text_actions)
        
        # add text observation to next_observations
        next_observations['text'] = self.build_text_obs(infos)
        next_observations['anchor'] = next_observations['image'].copy()

        return next_observations, rewards, dones, infos


    def build_text_obs(self, infos: Tuple[Dict]=None) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        for i in range(len(infos)):
            if 'ezpoints' in self.config.env.env_name.lower():
                text_formula = ''.join(str(element) for element in infos[i]['Formula']) if infos[i] is not None else ''
                obs = GYM_CARDS_EZPOINTS_TEMPLATE.format(text_formula=text_formula)
            elif 'points24' in self.config.env.env_name.lower():
                text_formula = ''.join(str(element) for element in infos[i]['Formula']) if infos[i] is not None else ''
                obs = GYM_CARDS_POINTS24_TEMPLATE.format(text_formula=text_formula)
            elif 'numberline' in self.config.env.env_name.lower():
                obs = GYM_CARDS_NUMBERLINE_TEMPLATE
            elif "blackjack" in self.config.env.env_name.lower():
                obs = GYM_CARDS_BLACKJACK_TEMPLATE
            else:
                raise ValueError(f"Unsupported environment: {self.config.env.env_name}")
            postprocess_text_obs.append(obs)
        return postprocess_text_obs


class WebshopEnvironmentManager(EnvironmentManagerBase):
    MAX_PROMPT_CHAR_LENGTH = 13000

    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
    
    def reset(self, kwargs) -> Dict[str, Any]:
        reset_kwargs = kwargs if isinstance(kwargs, dict) else {}
        batch_size = reset_kwargs.get("batch_size")
        obs, infos = self.envs.reset(batch_size=batch_size)
        self.tasks = self.extract_task(obs)
        obs = self.format_obs(obs)
        # infos = [None] * self.envs.num_envs
        observations = {'text': self.build_text_obs(obs, infos, init=True), 
                        'image': None, 
                        'anchor': obs.copy()
                        }
        self.pre_text_obs = obs
        self.memory.reset(batch_size = len(infos))
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions)

        next_obs = self.format_obs(next_obs)

        self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        self.pre_text_obs = next_obs

        next_observations = {
            'text': self.build_text_obs(next_obs, infos),
            'image': None,
            'anchor': next_obs.copy()
        }
        # add action_valid to infos
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def extract_task(self, text_obs: List[str]):
        tasks = []
        for obs in text_obs:
            parts = obs.split(" [SEP] ")
            assert parts[1]=='Instruction:'
            tasks.append(parts[2])
        return tasks
    
    def format_obs(self, text_obs):
        postprocess_text_obs = []
        for i in range(len(text_obs)):
            parts = text_obs[i].split(" [SEP] ")
            # the index of self.tasks[i] in parts
            try:
                index = parts.index(self.tasks[i])
                reformatted_obs = " [SEP] ".join(f"'{p}'" for p in parts[index+1:])
            except:
                reformatted_obs = text_obs[i]

            postprocess_text_obs.append(reformatted_obs)

        return postprocess_text_obs
    
    def format_avail_actions(self, avail):
        actions = []

        for key in avail.keys():
            if key not in ["has_search_bar", "clickables"]:
                raise ValueError(f"Unknown key in available actions: {key}")

        if avail["has_search_bar"]:
            actions.append("search[<your query>]")

        for txt in avail["clickables"]:
            actions.append(f"click[{txt}]")

        return actions

    @staticmethod
    def _normalize_prompt_text(text: str) -> str:
        return str(text).replace("\n", " ").strip()

    @staticmethod
    def _truncate_middle(text: str, max_chars: int) -> str:
        text = str(text)
        if max_chars <= 0:
            return ""
        if len(text) <= max_chars:
            return text
        if max_chars <= 3:
            return text[:max_chars]

        left_chars = (max_chars - 3) // 2
        right_chars = max_chars - 3 - left_chars
        if right_chars <= 0:
            return text[:left_chars] + "..."
        return text[:left_chars] + "..." + text[-right_chars:]

    def _format_history_for_prompt(
        self,
        env_idx: int,
        history_length: int,
        max_chars: Optional[int] = None,
    ) -> Tuple[str, int]:
        history_records = self.memory[env_idx][-history_length:] if history_length > 0 else self.memory[env_idx]
        normalized_records = []
        for idx, record in enumerate(history_records, start=1):
            normalized_records.append(
                (
                    idx,
                    self._normalize_prompt_text(record.get("text_obs", "")),
                    self._normalize_prompt_text(record.get("action", "")),
                )
            )

        def build_history(observations: List[str]) -> str:
            history_chunks = []
            for (step_idx, _obs_text, action_text), obs_text in zip(normalized_records, observations):
                history_chunks.append(f"Observation {step_idx}: {obs_text}. Action {step_idx}: {action_text}.")
            return " ".join(history_chunks)

        observation_texts = [obs_text for _, obs_text, _ in normalized_records]
        full_history = build_history(observation_texts)
        if max_chars is None or len(full_history) <= max_chars:
            return full_history, len(history_records)

        fixed_length = 0
        for step_idx, _obs_text, action_text in normalized_records:
            fixed_length += len(f"Observation {step_idx}: . Action {step_idx}: {action_text}.")
        fixed_length += max(0, len(normalized_records) - 1)

        available_for_observations = max(0, max_chars - fixed_length)
        if not normalized_records:
            return "", 0

        total_weight = sum(range(1, len(normalized_records) + 1))
        truncated_observations = []
        remaining_budget = available_for_observations

        for idx, (_, obs_text, _action_text) in enumerate(normalized_records, start=1):
            if idx == len(normalized_records):
                budget = remaining_budget
            else:
                budget = int(available_for_observations * idx / total_weight)
                budget = min(budget, remaining_budget)
            truncated_observations.append(self._truncate_middle(obs_text, budget))
            remaining_budget = max(0, remaining_budget - budget)

        return build_history(truncated_observations), len(history_records)

    def _build_webshop_prompt(
        self,
        task_description: str,
        current_observation: str,
        available_actions: str,
        action_history: str = "",
        step_count: int = 0,
        history_length: int = 0,
        current_step: int = 1,
        include_history: bool = False,
    ) -> str:
        if include_history:
            return WEBSHOP_TEMPLATE.format(
                task_description=task_description,
                step_count=step_count,
                history_length=history_length,
                action_history=action_history,
                current_step=current_step,
                current_observation=current_observation,
                available_actions=available_actions,
            )
        return WEBSHOP_TEMPLATE_NO_HIS.format(
            task_description=task_description,
            current_observation=current_observation,
            available_actions=available_actions,
        )

    def build_text_obs(self, text_obs: List[str], infos: List[List[str]], init: bool = False) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
            
        for i in range(len(text_obs)):
            
            available_actions = self.format_avail_actions(infos[i]['available_actions'])
            reformatted_available_actions = ", ".join(f"'{s}'" for s in available_actions)

            task_description = self.tasks[i]
            normalized_observation = self._normalize_prompt_text(text_obs[i])

            if init or self.config.env.history_length <= 0:
                fixed_chars = len(
                    self._build_webshop_prompt(
                        task_description=task_description,
                        current_observation="",
                        available_actions=reformatted_available_actions,
                        include_history=False,
                    )
                )
                observation_budget = max(0, self.MAX_PROMPT_CHAR_LENGTH - fixed_chars)
                truncated_observation = self._truncate_middle(normalized_observation, observation_budget)
                obs = self._build_webshop_prompt(
                    task_description=task_description,
                    current_observation=truncated_observation,
                    available_actions=reformatted_available_actions,
                    include_history=False,
                )
            else:
                history_limit = int(getattr(self.config.env, "history_length", 0))
                _, valid_history_length = self._format_history_for_prompt(i, history_limit)
                fixed_chars = len(
                    self._build_webshop_prompt(
                        task_description=task_description,
                        current_observation="",
                        available_actions=reformatted_available_actions,
                        action_history="",
                        step_count=len(self.memory[i]),
                        history_length=valid_history_length,
                        current_step=len(self.memory[i]) + 1,
                        include_history=True,
                    )
                )
                max_dynamic_chars = self.MAX_PROMPT_CHAR_LENGTH - fixed_chars
                minimal_history_chars = len(self._format_history_for_prompt(i, history_limit, max_chars=0)[0])
                min_observation_chars = 64

                if max_dynamic_chars <= 0 or max_dynamic_chars < minimal_history_chars + min_observation_chars:
                    print("Warning len(obs) exceeds limit with history overhead; falling back to shorter history-free prompt")
                    fallback_fixed_chars = len(
                        self._build_webshop_prompt(
                            task_description=task_description,
                            current_observation="",
                            available_actions=reformatted_available_actions,
                            include_history=False,
                        )
                    )
                    fallback_budget = max(0, self.MAX_PROMPT_CHAR_LENGTH - fallback_fixed_chars)
                    truncated_observation = self._truncate_middle(normalized_observation, fallback_budget)
                    obs = self._build_webshop_prompt(
                        task_description=task_description,
                        current_observation=truncated_observation,
                        available_actions=reformatted_available_actions,
                        include_history=False,
                    )
                else:
                    observation_budget = min(len(normalized_observation), max_dynamic_chars - minimal_history_chars)
                    observation_budget = max(min_observation_chars, observation_budget)
                    history_budget = max(0, max_dynamic_chars - observation_budget)
                    action_history, valid_history_length = self._format_history_for_prompt(
                        i,
                        history_limit,
                        max_chars=history_budget,
                    )
                    truncated_observation = self._truncate_middle(normalized_observation, observation_budget)
                    obs = self._build_webshop_prompt(
                        task_description=task_description,
                        current_observation=truncated_observation,
                        available_actions=reformatted_available_actions,
                        action_history=action_history,
                        step_count=len(self.memory[i]),
                        history_length=valid_history_length,
                        current_step=len(self.memory[i]) + 1,
                        include_history=True,
                    )

                    while len(obs) > self.MAX_PROMPT_CHAR_LENGTH and observation_budget > 0:
                        overflow = len(obs) - self.MAX_PROMPT_CHAR_LENGTH
                        observation_budget = max(0, observation_budget - overflow)
                        history_budget = max(0, max_dynamic_chars - observation_budget)
                        action_history, valid_history_length = self._format_history_for_prompt(
                            i,
                            history_limit,
                            max_chars=history_budget,
                        )
                        truncated_observation = self._truncate_middle(normalized_observation, observation_budget)
                        obs = self._build_webshop_prompt(
                            task_description=task_description,
                            current_observation=truncated_observation,
                            available_actions=reformatted_available_actions,
                            action_history=action_history,
                            step_count=len(self.memory[i]),
                            history_length=valid_history_length,
                            current_step=len(self.memory[i]) + 1,
                            include_history=True,
                        )

                    if len(obs) > self.MAX_PROMPT_CHAR_LENGTH:
                        print(
                            f"Warning len(obs)={len(obs)} still exceeds limit after truncation; "
                            f"falling back to shorter history-free prompt",
                        )
                        fallback_fixed_chars = len(
                            self._build_webshop_prompt(
                                task_description=task_description,
                                current_observation="",
                                available_actions=reformatted_available_actions,
                                include_history=False,
                            )
                        )
                        fallback_budget = max(0, self.MAX_PROMPT_CHAR_LENGTH - fallback_fixed_chars)
                        truncated_observation = self._truncate_middle(normalized_observation, fallback_budget)
                        obs = self._build_webshop_prompt(
                            task_description=task_description,
                            current_observation=truncated_observation,
                            available_actions=reformatted_available_actions,
                            include_history=False,
                        )

            postprocess_text_obs.append(obs)

        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                score_value = float(info['task_score'])
                success['success_rate'].append(won_value)
                success['webshop_task_score (not success_rate)'].append(score_value)
                return

class AppWorldEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
    
    def reset(self, kwargs):
        text_obs, infos = self.envs.reset()
        
        self.supervisors = [info['supervisor'] for info in infos]
        self.memory.reset(batch_size = len(text_obs))
        self.tasks = text_obs.copy()
        self.pre_text_obs = text_obs

        full_text_obs = self.build_text_obs(text_obs, init=True)
        return {'text': full_text_obs, 'image': None, 'anchor': text_obs}, infos
    
    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)

        text_obs, rewards, dones, infos = self.envs.step(actions)

        self.memory.store({'text_obs': text_obs, 'action': actions})
        self.pre_text_obs = text_obs

        full_text_obs = self.build_text_obs(text_obs)

        # add action_valid to infos
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

        next_observations = {'text': full_text_obs, 'image': None, 'anchor': text_obs}
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos
    

    def build_text_obs(self, text_obs: List[str], init: bool = False) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        if init and self.supervisors is not None:
            for i in range(len(text_obs)):
                obs = APPWORLD_TEMPLATE_NO_HIS.format(
                        supervisor_first_name=self.supervisors[i]['first_name'],
                        supervisor_last_name=self.supervisors[i]['last_name'],
                        supervisor_email=self.supervisors[i]['email'],
                        supervisor_phone_number=self.supervisors[i]['phone_number'],
                        task_description=self.tasks[i],
                    )
                postprocess_text_obs.append(obs)
        else:
            for i in range(len(text_obs)):
                # Get last `history_length` steps
                recent_history = self.memory[i][-self.config.env.history_length:]
                valid_history_length = len(recent_history)
                start_index = len(self.memory[i]) - valid_history_length
                action_history = ""
                for j, record in enumerate(recent_history):
                    step_number = start_index + j + 1
                    action = record["action"]
                    env_obs = record["text_obs"]
                    action_history += f"\nCode {step_number}: \n{action}\n\nResult {step_number}: \n{env_obs}\n"
                
                if len(action_history) > 10000:
                    action_history = "... " + action_history[-10000:]

                obs = APPWORLD_TEMPLATE.format(
                        supervisor_first_name=self.supervisors[i]['first_name'],
                        supervisor_last_name=self.supervisors[i]['last_name'],
                        supervisor_email=self.supervisors[i]['email'],
                        supervisor_phone_number=self.supervisors[i]['phone_number'],
                        task_description=self.tasks[i],
                        step_count=len(self.memory[i]),
                        history_length=valid_history_length,
                        action_history=action_history.strip(),
                        current_step=len(self.memory[i]) + 1,
                        current_observation=text_obs[i],
                    )
                postprocess_text_obs.append(obs)
        return postprocess_text_obs

def make_envs(config):
    """
    Create enviroments 
    """ 
    # check if config.env.rollout.n is an integer
    if not isinstance(config.env.rollout.n, int):
        raise ValueError("config.env.rollout.n should be an integer")
    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    resources_per_worker = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)

    if "search" in config.env.env_name.lower():
        from agent_system.environments.env_package.search import build_search_envs, search_projection
        _envs = build_search_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_config=config.env)
        _val_envs = build_search_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_config=config.env)

        projection_f = partial(search_projection)
        envs = SearchEnvironmentManager(_envs, projection_f, config)
        val_envs = SearchEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "gym_cards" in config.env.env_name.lower():
        from agent_system.environments.env_package.gym_cards import build_gymcards_envs, gym_projection
        _envs = build_gymcards_envs(env_name=config.env.env_name, seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, resources_per_worker=resources_per_worker)
        _val_envs = build_gymcards_envs(env_name=config.env.env_name, seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, resources_per_worker=resources_per_worker)
        
        projection_f = partial(gym_projection, env_name=config.env.env_name)
        envs = GymCardEnvironmentManager(_envs, projection_f, config)
        val_envs = GymCardEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "alfworld" in config.env.env_name.lower():
        from agent_system.environments.env_package.alfworld import build_alfworld_envs, alfworld_projection
        if config.env.env_name == 'alfworld/AlfredThorEnv':
            alf_config_path = os.path.join(os.path.dirname(__file__), 'env_package/alfworld/configs/config_tw.yaml')
        elif config.env.env_name == 'alfworld/AlfredTWEnv':
            alf_config_path = os.path.join(os.path.dirname(__file__), 'env_package/alfworld/configs/config_tw.yaml')
        else:
            raise ValueError(f"Unsupported environment: {config.env.env_name}")

        env_kwargs = {
            'eval_dataset': config.env.alfworld.eval_dataset, # 'eval_in_distribution' or 'eval_out_of_distribution'
        }
        _envs = build_alfworld_envs(alf_config_path, config.env.seed, config.data.train_batch_size, group_n, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        _val_envs = build_alfworld_envs(alf_config_path, config.env.seed + 1000, config.data.val_batch_size, 1, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        
        projection_f = partial(alfworld_projection)
        envs = AlfWorldEnvironmentManager(_envs, projection_f, config)
        val_envs = AlfWorldEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "sokoban" in config.env.env_name.lower():
        from agent_system.environments.env_package.sokoban import build_sokoban_envs, sokoban_projection
        env_kwargs = {
            'dim_room': config.env.sokoban.dim_room,
            'num_boxes': config.env.sokoban.num_boxes,
            'max_steps': config.env.max_steps,
            'search_depth': config.env.sokoban.search_depth
        }
        _envs = build_sokoban_envs(config.env.seed, config.data.train_batch_size, group_n, mode=config.env.sokoban.mode, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        _val_envs = build_sokoban_envs(config.env.seed + 1000, config.data.val_batch_size, 1, mode=config.env.sokoban.mode, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        
        projection_f = partial(sokoban_projection)
        envs = SokobanEnvironmentManager(_envs, projection_f, config)
        val_envs = SokobanEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "webshop" in config.env.env_name.lower():
        from agent_system.environments.env_package.webshop import build_webshop_envs, webshop_projection
        from agent_system.environments.env_package.webshop.path_utils import (
            resolve_webshop_data_paths,
        )

        file_path, attr_path = resolve_webshop_data_paths(
            use_small=config.env.webshop.use_small,
        )
        env_kwargs = {
                    'observation_mode': 'text', 
                    'num_products': None, 
                    'human_goals': config.env.webshop.human_goals,
                    'file_path': file_path,
                    'attr_path': attr_path
                    }
        _envs = build_webshop_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        _val_envs = build_webshop_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)

        projection_f = partial(webshop_projection)
        envs = WebshopEnvironmentManager(_envs, projection_f, config)
        val_envs = WebshopEnvironmentManager(_val_envs, projection_f, config)
        import time
        time.sleep((config.data.train_batch_size * group_n + config.data.val_batch_size) * 0.1) # wait for the envs to be ready
        return envs, val_envs
    elif "appworld" in config.env.env_name.lower():
        from agent_system.environments.env_package.appworld import build_appworld_envs, appworld_projection
        _envs = build_appworld_envs(dataset_name='train', seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, start_server_id=0, resources_per_worker=resources_per_worker)
        _val_envs = build_appworld_envs(dataset_name='test_normal', seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, start_server_id=config.data.train_batch_size*group_n, resources_per_worker=resources_per_worker)
        
        projection_f = partial(appworld_projection)
        envs = AppWorldEnvironmentManager(_envs, projection_f, config)
        val_envs = AppWorldEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    else:
        print("Environment not supported")
        exit(1)
