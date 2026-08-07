#!/usr/bin/env python3
"""Parallel EB-ALFRED evaluation launcher for MemPrism.

Usage:
    python -m eb_alfred.parallel_eval \
        --model_name Qwen2.5-VL-7B-Instruct \
        --exp_name my-experiment \
        --eval_sets base \
        --num_workers 8
"""

import os
import sys
import json
import time
import argparse
import subprocess
import threading
import traceback
import signal
from pathlib import Path

# memcompiler repo root (five levels up from eb_alfred)
PROJECT_ROOT = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, PROJECT_ROOT)


def load_dataset_splits():
    """Load the ALFRED dataset splits."""
    split_path = os.environ.get(
        'ALFRED_SPLIT_PATH',
        os.path.join(PROJECT_ROOT, '..', 'EmbodiedBench',
                     'embodiedbench', 'envs', 'eb_alfred',
                     'data', 'splits', 'splits.json'))
    with open(split_path) as f:
        return json.load(f)


def run_worker(worker_id, config, episode_indices):
    """Run evaluation on assigned episodes (called in worker subprocess)."""
    from agent_system.environments.env_package.eb_alfred.evaluator import EB_AlfredEvaluator

    worker_exp_name = f"{config['exp_name']}/worker_{worker_id}"
    worker_config = dict(config)
    worker_config['selected_indexes'] = episode_indices
    worker_config['exp_name'] = worker_exp_name

    print(f"[Worker {worker_id}] Starting with {len(episode_indices)} "
          f"episodes: {episode_indices[:3]}"
          f"{'...' if len(episode_indices) > 3 else ''}", flush=True)

    try:
        evaluator = EB_AlfredEvaluator(worker_config)
        evaluator.check_config_valid()
        evaluator.evaluate_main()
        print(f"[Worker {worker_id}] Done.", flush=True)
        return 0
    except Exception as e:
        print(f"[Worker {worker_id}] FAILED: {e}", flush=True)
        traceback.print_exc()
        return 1


def merge_results(model_name, exp_name, num_workers, eval_set=None):
    """Merge per-worker results into a combined summary."""
    from embodiedbench.evaluator.summarize_result import average_json_values

    base_dir = Path('running/eb_alfred')
    all_results = []
    model_prefix = model_name.split('/')[-1]
    exp_prefix = f"{model_prefix}_{exp_name}"

    for i in range(num_workers):
        worker_dir = base_dir / exp_prefix / f"worker_{i}"
        if not worker_dir.exists():
            continue
        results_dirs = (
            [worker_dir / eval_set / 'results']
            if eval_set else worker_dir.glob("**/results")
        )
        for results_dir in results_dirs:
            if not results_dir.exists():
                continue
            for res_file in sorted(results_dir.glob("episode_*_final_res.json")):
                with open(res_file) as f:
                    all_results.append(json.load(f))

    if not all_results:
        print("No results found to merge!")
        print(f"Searched under: {base_dir / exp_prefix}")
        return

    merged_dir = (base_dir / exp_prefix / eval_set / 'results'
                  if eval_set else base_dir / exp_prefix / 'results')
    merged_dir.mkdir(parents=True, exist_ok=True)
    for old_result in merged_dir.glob("episode_*_final_res.json"):
        old_result.unlink()
    (merged_dir / "summary.json").unlink(missing_ok=True)

    for index, res in enumerate(all_results):
        out_path = merged_dir / f"episode_{index}_final_res.json"
        with open(out_path, 'w') as f:
            json.dump(res, f, ensure_ascii=False)

    average_json_values(str(merged_dir), output_file='summary.json')
    summary_path = merged_dir / 'summary.json'
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
        print(f"\n{'='*60}")
        print(f"Merged results ({len(all_results)} episodes)")
        print(f"{'='*60}")
        print(json.dumps(summary, indent=2))
    print(f"\nResults saved to: {merged_dir}")


def augment_summary_with_subsets(model_name, exp_name, eval_sets):
    """Add per-subset success/progress/reward to the aggregate summary.json.

    Additive only: the per-subset summaries (written by merge_results with
    eval_set=<name>) already exist; this reads each one and injects
    ``per_subset`` plus flat ``task_success_<subset>`` fields into the
    aggregate ``results/summary.json`` so validation summaries expose the
    per-subset breakdown without touching wandb.
    """
    base_dir = Path('running/eb_alfred')
    exp_prefix = f"{model_name.split('/')[-1]}_{exp_name}"
    agg_path = base_dir / exp_prefix / 'results' / 'summary.json'
    if not agg_path.exists():
        return
    try:
        with open(agg_path) as f:
            agg = json.load(f)
    except (OSError, ValueError):
        return

    per_subset = {}
    for eval_set in eval_sets:
        sub_results = base_dir / exp_prefix / eval_set / 'results'
        sub_path = sub_results / 'summary.json'
        if not sub_path.exists():
            continue
        try:
            with open(sub_path) as f:
                sub = json.load(f)
        except (OSError, ValueError):
            continue
        episodes = len(list(sub_results.glob("episode_*_final_res.json")))
        per_subset[eval_set] = {
            'task_success': float(sub.get('task_success', 0.0)),
            'task_progress': float(sub.get('task_progress', 0.0)),
            'reward': float(sub.get('reward', 0.0)),
            'episodes': episodes,
        }
        agg[f'task_success_{eval_set}'] = float(sub.get('task_success', 0.0))

    if not per_subset:
        return
    agg['per_subset'] = per_subset
    try:
        with open(agg_path, 'w') as f:
            json.dump(agg, f, ensure_ascii=False, indent=2)
    except OSError:
        return
    print("\nPer-subset task_success: " + ", ".join(
        f"{name}={vals['task_success']:.4f}" for name, vals in per_subset.items()))



UNITY_CRASH_MARKERS = (
    'Got a SIGABRT while executing native code',
    'XIO:  fatal IO error',
    'XIO: fatal IO error',
    'Unity command exited with -6',
)


def _terminate_process_group(process):
    """Terminate a worker and the Unity children it launched."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def launch_workers(
        num_workers, episode_chunks, config, eval_set,
        episode_timeout_sec=600, worker_retries=3, launch_stagger_sec=3):
    """Launch workers; restart an assigned chunk if Unity crashes or hangs."""
    script_path = os.path.abspath(__file__)
    env = os.environ.copy()
    env['DISPLAY'] = env.get('DISPLAY', ':1')
    display_ids = [
        value.strip().lstrip(':')
        for value in env.get('EB_ALFRED_X_DISPLAYS', '').split(',')
        if value.strip()
    ]
    active_worker_count = sum(bool(chunk) for chunk in episode_chunks)
    if display_ids:
        if (
            len(display_ids) < active_worker_count
            or len(set(display_ids)) != len(display_ids)
        ):
            raise ValueError(
                "EB_ALFRED_X_DISPLAYS must contain at least one unique "
                "X display per active Unity worker"
            )
    elif active_worker_count > 1:
        raise ValueError(
            "EB_ALFRED_X_DISPLAYS is required for multi-worker evaluation; "
            "assign one unique X screen to every active Unity worker"
        )

    processes = {}

    def start_worker(worker_id, chunk, attempt):
        worker_env = env.copy()
        worker_display = ''
        if display_ids:
            worker_display = display_ids[worker_id]
            worker_env['DISPLAY'] = f':{worker_display}'
            worker_env['EB_ALFRED_X_DISPLAY'] = worker_display
        cmd = [
            sys.executable, script_path,
            '--worker_id', str(worker_id),
            '--num_workers', str(num_workers),
            '--episode_indices', json.dumps(chunk),
            '--model_name', config['model_name'],
            '--model_type', config['model_type'],
            '--n_shots', str(config['n_shots']),
            '--down_sample_ratio', str(config['down_sample_ratio']),
            '--language_only', str(config['language_only']),
            '--exp_name', config['exp_name'],
            '--chat_history', str(config['chat_history']),
            '--detection_box', str(config['detection_box']),
            '--multistep', str(config['multistep']),
            '--resolution', str(config['resolution']),
            '--env_feedback', str(config['env_feedback']),
            '--eval_sets', eval_set,
            '--tp', str(config.get('tp', 1)),
        ]
        if config.get('planner_checkpoint'):
            cmd.extend([
                '--planner_checkpoint', str(config['planner_checkpoint']),
                '--planner_device', str(config.get('planner_device', 'cpu')),
                '--planner_text_model_name', str(config.get(
                    'planner_text_model_name',
                    'sentence-transformers/all-MiniLM-L6-v2')),
                '--planner_history_steps', str(config.get('planner_history_steps', 2)),
                '--planner_window_summary_channel', str(config.get(
                    'planner_window_summary_channel', 'legacy')),
                '--save_view_every', str(config.get('save_view_every', 1)),
                '--use_phi_model', str(config.get('use_phi_model', 1)),
                '--phi_model_name', str(config.get('phi_model_name', '')),
                '--phi_api_base', str(config.get('phi_api_base', '')),
            ])
            view_dir = (
                config.get('memprism_view_dir')
                or config.get('memcompiler_view_dir')
            )
            if view_dir:
                cmd.extend(['--memprism_view_dir', str(view_dir)])
        display_suffix = f" on X display :{worker_display}" if worker_display else ''
        retry_suffix = f" (retry {attempt}/{worker_retries})" if attempt else ''
        print(
            f"Launching worker {worker_id}: {len(chunk)} episodes"
            f"{display_suffix}{retry_suffix}", flush=True)
        process = subprocess.Popen(
            cmd, env=worker_env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
            start_new_session=True,
        )
        crash_event = threading.Event()

        def stream_output() -> None:
            if process.stdout is None:
                return
            for line in process.stdout:
                line = line.rstrip()
                if line:
                    print(f"  [W{worker_id}] {line}", flush=True)
                    if any(marker in line for marker in UNITY_CRASH_MARKERS):
                        crash_event.set()

        output_thread = threading.Thread(target=stream_output, daemon=True)
        output_thread.start()
        return {
            'process': process,
            'thread': output_thread,
            'chunk': chunk,
            'attempt': attempt,
            'crash_event': crash_event,
            'deadline': time.monotonic() + episode_timeout_sec * len(chunk),
        }

    for worker_id, chunk in enumerate(episode_chunks):
        if not chunk:
            continue
        processes[worker_id] = start_worker(worker_id, chunk, attempt=0)
        time.sleep(launch_stagger_sec)

    print(f"\nAll {len(processes)} workers launched. "
          f"Waiting for completion...\n", flush=True)

    # Keep compatibility with the lightweight fake process used in unit tests.
    if not all(hasattr(state['process'], 'poll') for state in processes.values()):
        exit_codes = {}
        for worker_id, state in processes.items():
            state['process'].wait()
            state['thread'].join()
            exit_codes[worker_id] = state['process'].returncode
        return exit_codes

    exit_codes = {}
    while processes:
        for worker_id, state in list(processes.items()):
            process = state['process']
            reason = None
            if state['crash_event'].is_set():
                reason = 'Unity native crash detected'
            elif time.monotonic() > state['deadline']:
                reason = (
                    f"worker timeout after {episode_timeout_sec * len(state['chunk'])}s")
            returncode = process.poll()
            if returncode is None and reason is None:
                continue
            if reason is None and returncode == 0:
                state['thread'].join()
                exit_codes[worker_id] = 0
                del processes[worker_id]
                continue
            if reason is None:
                reason = f'worker exited with code {returncode}'
            print(f"[Worker {worker_id}] {reason}.", flush=True)
            _terminate_process_group(process)
            state['thread'].join(timeout=15)
            if state['attempt'] >= worker_retries:
                print(f"[Worker {worker_id}] retries exhausted.", flush=True)
                exit_codes[worker_id] = process.returncode or 1
                del processes[worker_id]
            else:
                processes[worker_id] = start_worker(
                    worker_id, state['chunk'], state['attempt'] + 1)
        time.sleep(1)

    return exit_codes


def main():
    parser = argparse.ArgumentParser(
        description='Parallel EB-ALFRED evaluation with MemPrism')

    # worker mode (internal)
    parser.add_argument('--worker_id', type=int, default=None)
    parser.add_argument('--episode_indices', type=str, default=None)

    # shared config
    parser.add_argument('--model_name', type=str,
                        default='Qwen2.5-VL-7B-Instruct')
    parser.add_argument('--model_type', type=str, default='remote')
    parser.add_argument('--n_shots', type=int, default=10)
    parser.add_argument('--down_sample_ratio', type=float, default=1.0)
    parser.add_argument('--language_only', type=int, default=0)
    parser.add_argument('--exp_name', type=str, default='memprism-eb-alfred')
    parser.add_argument('--chat_history', type=int, default=0)
    parser.add_argument('--detection_box', type=int, default=0)
    parser.add_argument('--multistep', type=int, default=0)
    parser.add_argument('--resolution', type=int, default=500)
    parser.add_argument('--env_feedback', type=int, default=1)
    parser.add_argument('--tp', type=int, default=1)
    parser.add_argument('--eval_sets', type=str, default='base')
    parser.add_argument(
        '--router_checkpoint', '--planner_checkpoint',
        dest='planner_checkpoint', type=str, default='')
    parser.add_argument(
        '--router_device', '--planner_device',
        dest='planner_device', type=str, default='cpu')
    parser.add_argument(
        '--router_text_model_name', '--planner_text_model_name',
        dest='planner_text_model_name', type=str,
        default='sentence-transformers/all-MiniLM-L6-v2')
    parser.add_argument(
        '--router_history_steps', '--planner_history_steps',
        dest='planner_history_steps', type=int, default=2)
    parser.add_argument(
        '--router_window_summary_channel', '--planner_window_summary_channel',
        dest='planner_window_summary_channel', type=str, default='legacy')
    parser.add_argument(
        '--memprism_view_dir', '--memcompiler_view_dir',
        dest='memprism_view_dir', type=str, default='')
    parser.add_argument('--save_view_every', type=int, default=1)
    parser.add_argument('--use_phi_model', type=int, default=1)
    parser.add_argument('--phi_model_name', type=str, default='')
    parser.add_argument('--phi_api_base', type=str, default='')

    # launcher-only
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--episode_timeout_sec', type=int, default=600)
    parser.add_argument('--worker_retries', type=int, default=3)
    parser.add_argument('--launch_stagger_sec', type=float, default=3)
    parser.add_argument('--merge_only', action='store_true')

    args = parser.parse_args()

    # ── worker mode ──────────────────────────────────────────
    if args.worker_id is not None:
        if args.episode_indices is None:
            print("ERROR: --episode_indices required in worker mode")
            sys.exit(1)
        episode_indices = json.loads(args.episode_indices)
        config = {
            'model_name': args.model_name,
            'model_type': args.model_type,
            'n_shots': args.n_shots,
            'down_sample_ratio': 1.0,  # pre-filtered by launcher
            'language_only': args.language_only,
            'exp_name': args.exp_name,
            'chat_history': args.chat_history,
            'detection_box': args.detection_box,
            'multistep': args.multistep,
            'resolution': args.resolution,
            'env_feedback': args.env_feedback,
            'tp': args.tp,
            'eval_sets': [args.eval_sets],
            'planner_checkpoint': args.planner_checkpoint,
            'planner_device': args.planner_device,
            'planner_text_model_name': args.planner_text_model_name,
            'planner_history_steps': args.planner_history_steps,
            'planner_window_summary_channel': args.planner_window_summary_channel,
            'memprism_view_dir': args.memprism_view_dir,
            'memcompiler_view_dir': args.memprism_view_dir,
            'save_view_every': args.save_view_every,
            'use_phi_model': args.use_phi_model,
            'phi_model_name': args.phi_model_name,
            'phi_api_base': args.phi_api_base,
        }
        sys.exit(run_worker(args.worker_id, config, episode_indices))

    # ── launcher mode ────────────────────────────────────────
    if args.merge_only:
        merge_results(args.model_name, args.exp_name, args.num_workers)
        return

    splits = load_dataset_splits()
    eval_sets = [s.strip() for s in args.eval_sets.split(',')]

    base_config = {
        'model_name': args.model_name,
        'model_type': args.model_type,
        'n_shots': args.n_shots,
        'down_sample_ratio': args.down_sample_ratio,
        'language_only': args.language_only,
        'exp_name': args.exp_name,
        'chat_history': args.chat_history,
        'detection_box': args.detection_box,
        'multistep': args.multistep,
        'resolution': args.resolution,
        'env_feedback': args.env_feedback,
        'tp': args.tp,
        'planner_checkpoint': args.planner_checkpoint,
        'planner_device': args.planner_device,
        'planner_text_model_name': args.planner_text_model_name,
        'planner_history_steps': args.planner_history_steps,
        'planner_window_summary_channel': args.planner_window_summary_channel,
        'memprism_view_dir': args.memprism_view_dir,
        'memcompiler_view_dir': args.memprism_view_dir,
        'save_view_every': args.save_view_every,
        'use_phi_model': args.use_phi_model,
        'phi_model_name': args.phi_model_name,
        'phi_api_base': args.phi_api_base,
    }

    all_exit_codes = {}
    for eval_set in eval_sets:
        print(f"\n{'='*60}\nEval set: {eval_set}\n{'='*60}")

        dataset = splits[eval_set]
        total_episodes = len(dataset)
        indices = list(range(total_episodes))
        if 0 < args.down_sample_ratio < 1:
            step = round(1 / args.down_sample_ratio)
            indices = indices[0:total_episodes:step]

        nw = min(args.num_workers, len(indices))
        print(f"Episodes: {len(indices)}, Workers: {nw}")

        chunks = [[] for _ in range(nw)]
        for i, idx in enumerate(indices):
            chunks[i % nw].append(idx)

        exit_codes = launch_workers(
            nw, chunks, base_config, eval_set,
            episode_timeout_sec=args.episode_timeout_sec,
            worker_retries=args.worker_retries,
            launch_stagger_sec=args.launch_stagger_sec)
        all_exit_codes.update({f'{eval_set}:{wid}': rc for wid, rc in exit_codes.items()})
        merge_results(args.model_name, args.exp_name, nw, eval_set=eval_set)

        failed = [wid for wid, rc in exit_codes.items() if rc != 0]
        if failed:
            print(f"\nWARNING: {len(failed)} workers failed: {failed}")
        else:
            print(f"\nAll {nw} workers completed successfully.")

    merge_results(args.model_name, args.exp_name, args.num_workers)
    augment_summary_with_subsets(args.model_name, args.exp_name, eval_sets)

    total_failed = sum(1 for rc in all_exit_codes.values() if rc != 0)
    if total_failed > 0:
        print(f"\n{total_failed}/{len(all_exit_codes)} workers had errors.")
        sys.exit(1)


if __name__ == '__main__':
    main()
