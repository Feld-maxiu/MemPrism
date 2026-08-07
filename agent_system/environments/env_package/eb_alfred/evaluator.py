"""EB-ALFRED evaluator with action-name output and parse-error handling.

Adapted from EmbodiedBench's eb_alfred_evaluator.py.  Imports the AI2THOR
environment from EmbodiedBench but uses our own planner, prompts, examples,
and action-space filtering.
"""

import os
import json
import time
import numpy as np
from tqdm import tqdm

from embodiedbench.envs.eb_alfred.EBAlfEnv import EBAlfEnv, ValidEvalSets
from embodiedbench.evaluator.summarize_result import average_json_values
from embodiedbench.evaluator.evaluator_utils import (
    load_saved_data, update_config_with_args,
)
from embodiedbench.main import logger

from agent_system.environments.env_package.eb_alfred.planner import MemPrismVLMPlanner, VLMPlanner
from agent_system.environments.env_package.eb_alfred.config.system_prompts import alfred_system_prompt
from agent_system.environments.env_package.eb_alfred.env_filter import apply_filter
from agent_system.view_planner.encoder import DEFAULT_MINILM_MODEL_NAME

_EXAMPLE_PATH = os.path.join(os.path.dirname(__file__),
                              'config', 'alfred_examples.json')
_LONG_HORIZON_EXAMPLE_PATH = os.path.join(
    os.path.dirname(__file__), 'config', 'alfred_long_horizon_examples.json')


def build_text_observation(
    env,
    instruction: str,
    step_idx: int,
    observation=None,
) -> str:
    """Build text from the same event snapshot as the saved RGB frame."""
    metadata = {}
    if isinstance(observation, dict):
        metadata = observation.get("event_metadata") or {}
    if not metadata:
        try:
            metadata = env.env.last_event.metadata
        except Exception:
            metadata = {}
    objects = metadata.get("objects", [])

    visible = []
    held = []
    for obj in objects:
        name = obj.get("objectType", "unknown")
        if obj.get("isPickedUp"):
            held.append(f"- {name} (held)")
        elif obj.get("visible"):
            visible.append(f"- {name} (visible)")

    parts = [f"Task: {instruction}", f"Step: {step_idx + 1}"]
    if visible:
        parts.append("Visible objects:\n" + "\n".join(visible))
    if held:
        parts.append("Held objects:\n" + "\n".join(held))
    return "\n".join(parts)


class EB_AlfredEvaluator:
    def __init__(self, config):
        self.model_name = config['model_name']
        self.eval_set = ValidEvalSets[0]
        self.config = config
        self.env = None
        self.planner = None
        self._consecutive_parse_errors = 0

    def check_config_valid(self):
        if self.config['multistep'] + self.config['chat_history'] > 1:
            raise ValueError(
                "Only one of multistep, chat_history can be enabled.")
        if self.config['language_only'] and self.config['multistep']:
            logger.warning("Language-only + multistep is unsupported; "
                           "disabling multistep.")
            self.config['multistep'] = 0

    @staticmethod
    def _load_examples(eval_set):
        path = (_LONG_HORIZON_EXAMPLE_PATH if eval_set == 'long_horizon'
                else _EXAMPLE_PATH)
        with open(path, 'r') as f:
            return json.load(f)

    def save_episode_metric(self, episode_info):
        env = self.env
        if len(env.selected_indexes):
            episode_idx = env.selected_indexes[env._current_episode_num - 1] + 1
        else:
            episode_idx = env._current_episode_num
        filename = f'episode_{episode_idx}_final_res.json'
        res_path = os.path.join(env.log_path, 'results')
        os.makedirs(res_path, exist_ok=True)
        with open(os.path.join(res_path, filename), 'w', encoding='utf-8') as f:
            json.dump(episode_info, f, ensure_ascii=False)

    def evaluate_main(self):
        valid_eval_sets = self.config.get('eval_sets', ValidEvalSets)
        valid_eval_sets = list(valid_eval_sets)
        if isinstance(valid_eval_sets, list) and len(valid_eval_sets) == 0:
            valid_eval_sets = ValidEvalSets

        for eval_set in valid_eval_sets:
            if self.env is not None:
                self.env.close()
            self.eval_set = eval_set
            logger.info(f'Current eval set: {eval_set}')

            model_short = self.model_name.split('/')[-1]
            exp = self.config['exp_name']
            exp_name = (f'{model_short}_{exp}/{eval_set}' if exp
                        else f'{model_short}/{eval_set}')

            self.env = EBAlfEnv(
                eval_set=self.eval_set,
                down_sample_ratio=self.config['down_sample_ratio'],
                exp_name=exp_name,
                selected_indexes=self.config.get('selected_indexes', []),
                detection_box=self.config.get('detection_box', False),
                resolution=self.config.get('resolution', 500),
            )

            examples = self._load_examples(self.eval_set)
            model_type = self.config.get('model_type', 'remote')
            planner_checkpoint = self.config.get('planner_checkpoint')
            if planner_checkpoint:
                view_save_dir = (
                    self.config.get('memprism_view_dir')
                    or self.config.get('memcompiler_view_dir')
                )
                if not view_save_dir:
                    view_save_dir = os.path.join(self.env.log_path, 'memprism_views')
                self.planner = MemPrismVLMPlanner(
                    self.model_name, model_type,
                    self.env.language_skill_set,
                    alfred_system_prompt, examples,
                    n_shot=self.config['n_shots'],
                    obs_key='head_rgb',
                    chat_history=False,
                    language_only=self.config['language_only'],
                    use_feedback=self.config.get('env_feedback', True),
                    multistep=0,
                    tp=self.config.get('tp', 1),
                    planner_checkpoint=planner_checkpoint,
                    planner_device=self.config.get('planner_device', 'cpu'),
                    planner_text_model_name=self.config.get(
                        'planner_text_model_name',
                        DEFAULT_MINILM_MODEL_NAME,
                    ),
                    planner_history_steps=self.config.get('planner_history_steps', 2),
                    planner_window_summary_channel=self.config.get(
                        'planner_window_summary_channel', 'legacy'),
                    view_save_dir=view_save_dir,
                    view_save_every=self.config.get('save_view_every', 1),
                    use_phi_model=bool(self.config.get('use_phi_model', True)),
                    phi_model_name=self.config.get('phi_model_name') or None,
                    phi_api_base=self.config.get('phi_api_base') or None,
                )
            else:
                self.planner = VLMPlanner(
                    self.model_name, model_type,
                    self.env.language_skill_set,
                    alfred_system_prompt, examples,
                    n_shot=self.config['n_shots'],
                    obs_key='head_rgb',
                    chat_history=self.config['chat_history'],
                    language_only=self.config['language_only'],
                    use_feedback=self.config.get('env_feedback', True),
                    multistep=self.config.get('multistep', 0),
                    tp=self.config.get('tp', 1),
                )

            self._evaluate()
            average_json_values(
                os.path.join(self.env.log_path, 'results'),
                output_file='summary.json',
            )
            with open(os.path.join(self.env.log_path, 'config.txt'), 'w') as f:
                f.write(str(self.config))

    def _evaluate(self):
        progress_bar = tqdm(total=self.env.number_of_episodes,
                            desc="Episodes")
        while self.env._current_episode_num < self.env.number_of_episodes:
            logger.info(
                f"Evaluating episode {self.env._current_episode_num} ...")
            episode_info = {
                'reward': [],
                'num_invalid_actions': 0,
                'empty_plan': 0,
                'num_parse_errors': 0,
            }
            self._consecutive_parse_errors = 0
            obs = self.env.reset()

            # scene-aware action filtering
            apply_filter(self.env)

            img_path = self.env.save_image(obs)
            user_instruction = self.env.episode_language_instruction
            current_obs_text = build_text_observation(
                self.env,
                user_instruction,
                self.env._current_step,
                observation=obs,
            )
            print(f"Instruction: {user_instruction}")

            self.planner.reset()
            self.planner.set_actions(self.env.language_skill_set)
            done = False
            while not done:
                try:
                    planner_obs = {
                        'image_path': img_path,
                        'observation_text': current_obs_text,
                    }
                    action, reasoning = self.planner.act(
                        planner_obs, user_instruction)
                    print(f"Planner Output Action: {action}")

                    if action == -2:  # empty plan
                        episode_info['empty_plan'] = 1
                        self.env.episode_log.append({
                            'last_action_success': 0.0,
                            'action_id': -2,
                            'action_description': 'empty plan',
                            'reasoning': reasoning,
                        })
                        info = {
                            'task_success': episode_info.get('task_success', 0),
                            'task_progress': episode_info.get('task_progress', 0),
                            'env_step': self.env._current_step,
                        }
                        break

                    if action == -1:  # parse error — retry
                        self._consecutive_parse_errors += 1
                        episode_info['num_parse_errors'] += 1
                        if self._consecutive_parse_errors >= 30:
                            logger.warning(
                                "30 consecutive parse errors, breaking")
                            info = {
                                'task_success': episode_info.get('task_success', 0),
                                'task_progress': episode_info.get('task_progress', 0),
                                'env_step': self.env._current_step,
                            }
                            break
                        continue

                    if isinstance(action, list):  # multi-action
                        self._consecutive_parse_errors = 0
                        limit = min(
                            self.env._max_episode_steps - self.env._current_step,
                            len(action))
                        for act in action[:limit]:
                            before_observation_text = current_obs_text
                            obs, reward, done, info = self.env.step(
                                act, reasoning=reasoning)
                            act_str = (act if isinstance(act, str)
                                       else self.env.language_skill_set[act])
                            print(f"Executed action: {act_str}, "
                                  f"Task success: {info['task_success']}")
                            img_path = self.env.save_image(obs)
                            current_obs_text = build_text_observation(
                                self.env,
                                user_instruction,
                                self.env._current_step,
                                observation=obs,
                            )
                            self.planner.update_info(
                                info,
                                result_observation_text=current_obs_text,
                                before_observation_text=before_observation_text,
                                reward=reward,
                                task_goal=user_instruction,
                                post_action_image_path=img_path,
                            )
                            episode_info['reward'].append(reward)
                            episode_info['num_invalid_actions'] += (
                                info['last_action_success'] == 0)
                            if done or not info['last_action_success']:
                                print("Invalid action or task complete. "
                                      "Replanning.")
                                break
                    else:  # single action
                        self._consecutive_parse_errors = 0
                        before_observation_text = current_obs_text
                        obs, reward, done, info = self.env.step(
                            action, reasoning=reasoning)
                        act_str = (action if isinstance(action, str)
                                   else self.env.language_skill_set[action])
                        print(f"Executed action: {act_str}, "
                              f"Task success: {info['task_success']}")
                        img_path = self.env.save_image(obs)
                        current_obs_text = build_text_observation(
                            self.env,
                            user_instruction,
                            self.env._current_step,
                            observation=obs,
                        )
                        self.planner.update_info(
                            info,
                            result_observation_text=current_obs_text,
                            before_observation_text=before_observation_text,
                            reward=reward,
                            task_goal=user_instruction,
                            post_action_image_path=img_path,
                        )
                        episode_info['reward'].append(reward)
                        episode_info['num_invalid_actions'] += (
                            info['last_action_success'] == 0)

                except Exception as e:
                    print(e)
                    time.sleep(30)

            # aggregate metrics
            episode_info['instruction'] = user_instruction
            episode_info['reward'] = np.mean(episode_info['reward']) if episode_info['reward'] else 0.0
            episode_info['task_success'] = info['task_success']
            episode_info['task_progress'] = info['task_progress']
            episode_info['num_steps'] = info['env_step']
            episode_info['planner_steps'] = self.planner.planner_steps
            episode_info['planner_output_error'] = self.planner.output_json_error
            episode_info['num_invalid_actions'] = episode_info['num_invalid_actions']
            episode_info['num_invalid_action_ratio'] = (
                episode_info['num_invalid_actions'] / info['env_step']
                if info['env_step'] > 0 else 0)
            episode_info['episode_elapsed_seconds'] = info.get(
                'episode_elapsed_seconds',
                time.time() - self.env._episode_start_time)
            if hasattr(self.planner, 'view_action_attempt_counts'):
                attempt_dist = dict(self.planner.view_action_attempt_counts)
                executed_dist = dict(self.planner.view_action_executed_counts)
                episode_info['num_view_planner_attempts'] = sum(attempt_dist.values())
                episode_info['num_executed_view_steps'] = sum(executed_dist.values())
                episode_info['num_unique_view_actions_attempted'] = len(attempt_dist)
                episode_info['num_unique_view_actions'] = len(executed_dist)
                episode_info['view_action_attempt_distribution_json'] = json.dumps(
                    attempt_dist, ensure_ascii=False)
                episode_info['view_action_distribution_json'] = json.dumps(
                    executed_dist, ensure_ascii=False)
            if hasattr(self.planner, 'annotator'):
                phi_stats = getattr(self.planner.annotator, '_stats', {})
                episode_info['phi_total'] = int(phi_stats.get('total', 0))
                episode_info['phi_model_primary'] = int(
                    phi_stats.get('model_primary', 0))
                episode_info['phi_model_invalid'] = int(
                    phi_stats.get('model_invalid', 0))
                episode_info['phi_rule_only'] = int(phi_stats.get('rule_only', 0))
                episode_info['phi_bbox_total'] = int(
                    getattr(self.planner, 'phi_bbox_total', 0))
                episode_info['phi_valid_crop_total'] = int(
                    getattr(self.planner, 'phi_valid_crop_total', 0))
                episode_info['phi_steps_with_bbox'] = int(
                    getattr(self.planner, 'phi_steps_with_bbox', 0))
                episode_info['phi_steps_with_crop'] = int(
                    getattr(self.planner, 'phi_steps_with_crop', 0))

            self.env.save_episode_log()
            self.save_episode_metric(episode_info)
            progress_bar.update()
