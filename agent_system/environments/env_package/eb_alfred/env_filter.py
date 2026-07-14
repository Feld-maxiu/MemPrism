"""Scene-aware action space filtering for EB-ALFRED.

Extracted from EmbodiedBench's EBAlfEnv so it can be used without modifying
the upstream environment code.
"""

import re as _re


def apply_filter(env):
    """Remove actions for objects not present in the current scene.

    Call after env.reset().  Modifies env.language_skill_set and
    env.action_space in place.

    Args:
        env: an EBAlfEnv instance that has been reset.
    """
    meta = env.env.last_event.metadata
    scene_objs = set(obj['objectType'] for obj in meta['objects'])

    def _base_type(action_name):
        """Extract base object type from an action, stripping _N suffixes."""
        if action_name.startswith('find a '):
            obj = action_name[len('find a '):]
        elif action_name.startswith('pick up the '):
            obj = action_name[len('pick up the '):]
        elif action_name.startswith('open the '):
            obj = action_name[len('open the '):]
        elif action_name.startswith('close the '):
            obj = action_name[len('close the '):]
        elif action_name.startswith('turn on the '):
            obj = action_name[len('turn on the '):]
        elif action_name.startswith('turn off the '):
            obj = action_name[len('turn off the '):]
        elif action_name.startswith('slice the '):
            obj = action_name[len('slice the '):]
        else:
            # put down / drop — keep unconditionally
            return None
        return _re.sub(r'_\d+$', '', obj)

    filtered = []
    removed = []
    for action in env.language_skill_set:
        base = _base_type(action)
        if base is None or base in scene_objs:
            filtered.append(action)
        else:
            removed.append(action)

    if removed:
        import logging
        logger = logging.getLogger("EB_logger")
        logger.info(
            f"Filtered {len(removed)}/{len(env.language_skill_set)} actions "
            f"(objects not in scene). Kept {len(filtered)}."
        )

    env.language_skill_set = filtered
    import gym
    env.action_space = gym.spaces.Discrete(len(filtered))
