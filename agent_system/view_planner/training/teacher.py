# Copyright 2026 MemCompiler Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Action-conditioned view teacher utilities.

The teacher is allowed to choose only a distribution over view actions.  It
must not produce, repair, or leak environment actions into view contents.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from agent_system.view_compiler.view_types import (
    ALL_VIEW_ACTIONS,
    ViewAction,
    get_action_space_description,
    view_action_from_dict,
    view_action_to_dict,
)


@dataclass(frozen=True)
class TeacherActionScore:
    """One soft teacher label for a joint view action."""

    a_view: ViewAction
    score: float
    rationale: str = ""

    def to_record(self) -> Dict[str, Any]:
        return {
            "a_view": view_action_to_dict(self.a_view),
            "score": float(self.score),
            "rationale": self.rationale,
        }


def build_action_conditioned_view_teacher_prompt(
    observation: Any,
    goal: Any,
    event_stream: Any,
    reference_next_action: Mapping[str, Any],
    target_vlm_spec: Optional[Mapping[str, Any]] = None,
    action_space_description: Optional[Mapping[str, Any]] = None,
    top_k: int = 5,
) -> str:
    """Build the action-conditioned view teacher prompt (V3 simplified)."""
    if action_space_description is None:
        action_space_description = get_action_space_description()

    payload = {
        "observation": observation,
        "goal": goal,
        "event_stream": str(event_stream),
        "reference_next_action": dict(reference_next_action),
        "target_vlm_spec": dict(target_vlm_spec or {}),
        "view_action_space": action_space_description,
    }

    return (
        "You are a view teacher for MemCompiler. Your job: select a view action "
    "(tau, window, filter, gamma) that best exposes the historical structure "
    "a frozen target VLM needs in order to predict the reference next action.\n\n"

    "=== OBJECTIVE (two-phase) ===\n"
    "Phase 1 — DISCRIMINATION: choose the view that provides the strongest "
    "discriminative signal for the reference next action — the organization "
    "that makes the necessary evidence most salient and unambiguous.\n"
    "Phase 2 — COST TIE-BREAK: only after Phase 1 identifies multiple equally "
    "discriminative candidates, prefer the lower-cost one. NEVER sacrifice "
    "tau-type match, evidence span, or structural clarity for cheaper axis "
    "values.\n\n"

    "Hard rules:\n"
    "- Do NOT generate, rewrite, or reveal the environment action.\n"
    "- Do NOT use future information.\n"
    "- window/filter decide which history is included; gamma only decides "
    "how the selected history is compressed and rendered.\n"
    "- Tau determines the organizing lens. The wrong tau hides evidence even "
    "if window/filter/gamma are correct.\n\n"

    "=== REASONING FLOW (follow this order) ===\n"
    "1. IDENTIFY the historical structure that the reference next action "
    "depends on. Ask yourself:\n"
    "   - Does it depend on SEQUENTIAL ORDER / recent progress / step-by-step "
    "subgoal tracking?\n"
    "   - Does it depend on the OUTCOME PATTERN of repeated actions on the same "
    "entity (attempt count, first success, outcome transitions)?\n"
    "   - Does it depend on the ACCUMULATED STATE of a specific entity "
    "(location, properties, inventory, holding)?\n"
    "   - Does it depend on PRECONDITION / DEPENDENCY chains linking the "
    "current situation to earlier events (exceptions, context, same-entity "
    "history)?\n"
    "This step determines tau. Do NOT default to sequential order unless it "
    "truly dominates.\n\n"
    "2. Based on the structure, SELECT TAU using the criteria below.\n"
    "3. Decide WINDOW: how far back does the required evidence span?\n"
    "4. Decide FILTER: would focusing on exception / state_update / "
    "no_observed_change sharpen the signal, or is full context needed?\n"
    "5. Decide GAMMA: at what granularity is the structure best visible?\n"
    "6. Only if two views are equally discriminative, apply COST TIE-BREAK.\n\n"

    "=== tau: four mutually exclusive view types ===\n"
    "Each tau answers a DIFFERENT diagnostic question. Never treat "
    "TemporalTrace as a default or fallback.\n\n"

    "1. TemporalTrace — Q: \"Does the next action depend on what happened "
    "most recently, IN ORDER?\"\n"
    "   key = step index\n"
    "   value = action + outcome_type + delta\n"
    '   e.g. Step 1 | go sink     | state_update   | agent.location -> sink\n'
    '        Step 2 | clean mug   | state_update   | mug.state -> clean\n'
    '        Step 3 | put mug cab | exception      | -\n'
    "   PREFER when:\n"
    "   - The critical signal is the most recent 1–2 steps or a specific "
    "recent subgoal sequence.\n"
    "   - You need to detect a loop / repeated behavior in timeline order.\n"
    "   - The next action directly continues or reverses the immediately "
    "preceding action.\n"
    "   AVOID when:\n"
    "   - The evidence is better expressed as entity state accumulation, "
    "action-outcome patterns, or dependency links. If a non-temporal "
    "organization would show the same evidence more compactly and clearly, "
    "do NOT pick TemporalTrace.\n"
    "   - The key question is \"what is the state of X?\" or \"have I tried "
    "Y on Z before?\" or \"why did W fail earlier?\".\n\n"

    "2. ActionEffect — Q: \"Does the next action depend on what happened "
    "when this action was tried on this entity before?\"\n"
    "   key = (action_type, entity)\n"
    "   value = attempt count + each attempt's outcome/delta\n"
    '   e.g. clean + mug:\n'
    '          attempt 1 -> state_update: mug.state -> clean\n'
    '        put + mug:\n'
    '          attempt 1 -> exception\n'
    '          attempt 2 -> state_update: mug.location -> cabinet\n'
    "   PREFER when:\n"
    "   - The same action+entity pair appears ≥2 times in history, and the "
    "next action's justification depends on how those attempts turned out.\n"
    "   - You need to know \"did this action already succeed/fail on this "
    "entity?\" or \"what was the last outcome of this action pattern?\".\n"
    "   - The reference next action is a retry, a variant, or a deliberate "
    "switch after seeing repeated outcomes.\n"
    "   AVOID when:\n"
    "   - There are no repeated action-entity pairs, or the repetition is "
    "irrelevant to the next decision.\n\n"

    "3. EntityState — Q: \"Does the next action depend on what a specific "
    "entity currently IS or WHERE it is?\"\n"
    "   key = entity\n"
    "   value = key -> new_value sequence over time\n"
    '   e.g. mug:\n'
    '          location: sink -> cabinet\n'
    '          state: dirty -> clean\n'
    '        agent:\n'
    '          location: kitchen -> sink\n'
    '          holding: - -> mug -> -\n'
    "   PREFER when:\n"
    "   - The next action's justification hinges on an entity's current "
    "location, state, property, or inventory status.\n"
    "   - The goal or the reference next action explicitly references a "
    "specific entity and its target state/location.\n"
    "   - You need to compare or track entity properties across steps.\n"
    "   AVOID when:\n"
    "   - Entity identity is not the organizing principle — the question "
    "is about action patterns or step ordering instead.\n\n"

    "4. DependencyChain — Q: \"Does goal completion or the reference next "
    "action depend on explaining the current/latest event by linking it to "
    "relevant prior events?\"\n"
    "   key = current/latest event as anchor\n"
    "   value = linked previous events, with the immediate previous event "
    "first, then same-entity or shared state/delta-key-prefix events, then "
    "nearest earlier context events\n"
    '   e.g. Step 10: put mug in cabinet | exception\n'
    '          linked: Step 9: open cabinet (immediate previous event first)\n'
    '                  Step 8: take mug (same_entity: mug)\n'
    '                  Step 7: go cabinet (shared state/delta key prefix)\n'
    "   PREFER when:\n"
    "   - Goal completion or the reference next action requires explaining "
    "why the current/latest event happened in terms of earlier events.\n"
    "   - The reference next action is a recovery, a workaround, or a "
    "departure from the obvious next step — especially after an exception "
    "or a no_observed_change run.\n"
    "   - The justification requires connecting the current event to "
    "earlier preconditions, entity context, or prior failures.\n"
    "   - The dominant signal is NOT a single latest outcome, but a "
    "multi-step causal or contextual chain.\n"
    "   AVOID when:\n"
    "   - The next action can be fully justified by a single recent step "
    "or a single entity's current state without backtracking.\n\n"

    "=== window: evidence span ===\n"
    "recent_short = last 4 steps\n"
    "recent_long  = last 8 steps\n"
    "all          = entire history\n"
    "Let the required evidence span determine the window — do NOT default "
    "to recent_short.\n"
    "- Use recent_short only when ALL discriminative evidence is confined "
    "to the last 4 steps.\n"
    "- Use recent_long / all when the evidence draws on earlier state "
    "accumulation, dependency chains, repeated-attempt patterns spanning "
    ">4 steps, or earlier subgoal completions.\n\n"

    "=== filter: outcome filter ===\n"
    "all: include all events\n"
    "exception: include only exception events\n"
    "state_update: include only state_update events\n"
    "no_observed_change: include only no_observed_change events\n"
    "Choose the most selective filter that preserves ALL necessary "
    "discriminative evidence. Use all only when the contrast between "
    "different outcome types is itself important. Do not use all as a "
    "default for safety — if only exceptions or only state_updates matter "
    "for the signal, filter accordingly.\n"
    "For DependencyChain, current/latest event and immediate previous event "
    "are always preserved from the full unfiltered stream; window/filter "
    "only affect extra historical candidates.\n\n"

    "=== gamma: rendering granularity ===\n"
    "fine: preserve all selected events/items. Use when exact order, "
    "exact attempt, exact parameter/value, or fine distinctions between "
    "similar events are required.\n"
    "medium: preserve all discriminative turning points and state/outcome "
    "changes; collapse only clearly redundant repetitions.\n"
    "coarse: preserve endpoints, latest state/outcome, exceptions, "
    "outcome transitions, and task-relevant entity events; collapse "
    "redundant runs with summary counts.\n"
    "Do NOT default to fine. Match gamma to what the structure needs:\n"
    "- If the diagnostic signal is in aggregate patterns, outcome "
    "transitions, or entity state evolution, medium or coarse can be MORE "
    "discriminative than fine because they suppress noise and highlight "
    "structure.\n"
    "- Use fine only when losing ordering, exact values, or step-level "
    "distinctions would destroy the discriminative signal.\n\n"
    "Default gamma guardrails:\n"
    "- If window = recent_short (only 4 steps), default to gamma = fine "
    "unless compression clearly preserves all discriminative evidence.\n"
    "- If window = recent_long or all, default to gamma = medium; use fine "
    "only when exact ordering/details remain critical.\n"
    "- Use coarse only when high-level confirmation suffices and compression "
    "cannot hide key evidence.\n\n"

    "View-specific gamma behavior:\n"
    "TemporalTrace: coarse keeps first/latest events, exceptions, outcome "
    "transitions, and repeated-run counts; medium keeps state_update/"
    "exception events and representative no_observed_change runs; fine "
    "keeps the full sequence.\n"
    "ActionEffect: coarse shows attempt count, first/latest attempts, "
    "first state_update/exception, and outcome histogram per group; "
    "medium shows outcome-transition attempts and recent attempts; fine "
    "shows all attempts.\n"
    "EntityState: coarse shows initial -> latest plus key intermediate "
    "values; medium shows all distinct value changes; fine shows every "
    "state_update with source step/action.\n"
    "DependencyChain: coarse: up to 6 chain events; medium: up to 8 chain "
    "events; fine: up to 10 chain events. All granularities keep the "
    "current/latest anchor and prioritize the immediate previous event "
    "before additional linked history.\n\n"

    "=== COST TIE-BREAK (Phase 2 only) ===\n"
    "Apply ONLY when two or more view candidates are equally discriminative "
    "after Phase 1. The order is:\n"
    "  shorter window < longer window\n"
    "  more selective filter < all\n"
    "  coarse < medium < fine\n"
    "NEVER downgrade tau-type match, evidence span, or structural clarity "
    "to save cost. NEVER select recent_short + fine just because it is the "
    "most common or safest configuration.\n\n"

    "Return top-{top_k} soft labels as a distribution. Scores should sum "
    "to approximately 1. Rationales are for logging only.\n\n"

    "Input JSON:\n"
    f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"

    "Output JSON schema:\n"
    "{\n"
    '  "teacher_distribution": [\n'
    "    {\n"
    '      "a_view": {"tau": "ActionEffect", "window": "recent_short", '
    '"filter": "exception", "gamma": "fine"},\n'
    '      "score": 0.52,\n'
    '      "rationale": "brief note"\n'
    "    }\n"
    "  ]\n"
    "}\n"
    f"Return at most {top_k} items."
    )


def build_mind2web_action_conditioned_view_teacher_prompt(
    current_summary: Mapping[str, Any],
    goal: Any,
    history: Sequence[Mapping[str, Any]],
    reference_next_action: Mapping[str, Any],
    summary_diffs: Optional[Sequence[Mapping[str, Any]]] = None,
    observation_stats: Optional[Mapping[str, Any]] = None,
    target_vlm_spec: Optional[Mapping[str, Any]] = None,
    action_space_description: Optional[Mapping[str, Any]] = None,
    top_k: int = 5,
) -> str:
    """Build the Mind2Web summary-based action-conditioned view teacher prompt.

    The default teacher prompt above is kept for ALFWorld-style symbolic
    trajectories. Mind2Web uses compact page summaries because raw candidate
    windows are large and web state is better represented as interaction trace.
    """
    if action_space_description is None:
        raw_space = get_action_space_description()
        action_space_description = {
            "tau": raw_space["tau"],
            "window": raw_space["sigma"]["window"],
            "filter": raw_space["sigma"]["filter"],
            "gamma": raw_space["gamma"],
            "num_actions": raw_space["num_actions"],
        }

    payload = {
        "goal": goal,
        "current_summary": dict(current_summary),
        "prior_summary_events": [dict(item) for item in history],
        "summary_diffs": list(summary_diffs or []),
        "reference_next_action": dict(reference_next_action),
        "observation_stats": dict(observation_stats or {}),
        "target_vlm_spec": dict(target_vlm_spec or {}),
        "view_action_space": action_space_description,
    }

    return (
        "You are a Mind2Web view teacher for MemCompiler. Your job is to select "
        "a view action (tau, window, filter, gamma) that best exposes the "
        "historical web interaction structure a frozen target VLM needs in "
        "order to predict the reference next action.\n\n"

        "You are given compact summaries, not raw HTML. Do not request raw HTML "
        "and do not generate environment actions. Choose only view actions.\n\n"

        "=== Mind2Web evidence model ===\n"
        "- current_summary describes the current candidate-window page state: "
        "surface_state, focus_label, page_topic, active_nav, visible_ctas, "
        "global_nav_items, state_flags, anchors, and focal_text.\n"
        "- prior_summary_events contains ALL previous decision points. Each item "
        "contains a compact summary, the human expert action, and a compact "
        "outcome_summary. Use the full history to decide whether the required "
        "evidence fits recent_short, recent_long, or all.\n"
        "- summary_diffs are rule-derived hints about changed summary keys. They "
        "are useful evidence, but you should not blindly trust them if the "
        "summaries and actions suggest a different structure.\n\n"

        "=== tau selection for web trajectories ===\n"
        "TemporalTrace: choose when the next action depends on the ordered "
        "navigation/input sequence, such as Menu -> category -> CTA, or when "
        "recent progress is the main evidence.\n"
        "ActionEffect: choose when repeated attempts of the same action on the "
        "same target matter, such as retrying clicks, repeated typing, or "
        "observing no change after an action.\n"
        "EntityState: choose when the next action depends on accumulated web "
        "slots such as active_nav, page_topic, focused_input, typed_value, "
        "selected_filter, dialog state, or form progress.\n"
        "DependencyChain: choose when the useful evidence should be organized "
        "around the latest/current event as an anchor plus linked previous "
        "events. The implementation links the immediate previous event first, "
        "then same-entity or shared-delta-key events, then nearest earlier "
        "context; treat it as heuristic dependency evidence, not a semantic "
        "prerequisite graph.\n\n"

        "=== window/filter/gamma guidance ===\n"
        "- recent_short means the last 4 steps contain all discriminative "
        "evidence; recent_long means the last 8 steps are needed; all means "
        "earlier steps are required.\n"
        "- filter=all is usually appropriate for web navigation traces. Use "
        "exception, state_update, or no_observed_change only when that outcome "
        "type is the discriminative signal.\n"
        "- gamma=fine keeps exact step-level details. Use it for short histories "
        "or similar targets. Use medium/coarse when the structure is obvious "
        "from accumulated slots or high-level navigation.\n"
        "- Apply cost tie-break only after discriminative quality is equal: "
        "shorter window, more selective filter, and lower gamma cost are better.\n\n"

        f"Return top-{top_k} soft labels as a distribution. Scores should sum "
        "to approximately 1. Rationales are for logging only.\n\n"

        "Input JSON:\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"

        "Output JSON schema:\n"
        "{\n"
        '  "teacher_distribution": [\n'
        "    {\n"
        '      "a_view": {"tau": "TemporalTrace", "window": "recent_short", '
        '"filter": "all", "gamma": "fine"},\n'
        '      "score": 0.52,\n'
        '      "rationale": "brief note"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        f"Return at most {top_k} items."
    )


def _coerce_teacher_records(raw_output: Any) -> List[Mapping[str, Any]]:
    if isinstance(raw_output, str):
        raw_output = json.loads(raw_output)
    if isinstance(raw_output, Mapping):
        records = raw_output.get("teacher_distribution", raw_output.get("distribution", []))
    else:
        records = raw_output
    if records is None:
        return []
    return list(records)


def normalize_teacher_distribution(
    raw_output: Any,
    top_k: Optional[int] = None,
) -> List[TeacherActionScore]:
    """Parse, deduplicate, clip, and normalize teacher soft labels."""
    records = _coerce_teacher_records(raw_output)
    merged: Dict[int, Dict[str, Any]] = {}

    for item in records:
        if not isinstance(item, Mapping):
            continue
        action_data = item.get("a_view", item.get("view_action", item))
        try:
            action = view_action_from_dict(action_data)
        except (TypeError, ValueError):
            continue
        score = float(item.get("score", item.get("probability", 0.0)) or 0.0)
        score = max(0.0, score)
        idx = action.action_index
        rationale = str(item.get("rationale", ""))
        if idx not in merged:
            merged[idx] = {
                "a_view": action,
                "score": score,
                "rationales": [rationale] if rationale else [],
            }
        else:
            merged[idx]["score"] += score
            if rationale:
                merged[idx]["rationales"].append(rationale)

    if not merged:
        return []

    total = sum(float(x["score"]) for x in merged.values())
    if total <= 0.0:
        total = float(len(merged))
        for value in merged.values():
            value["score"] = 1.0

    dist = [
        TeacherActionScore(
            a_view=value["a_view"],
            score=float(value["score"]) / total,
            rationale=" | ".join(value["rationales"]),
        )
        for value in merged.values()
    ]
    dist.sort(key=lambda x: x.score, reverse=True)
    if top_k is not None:
        dist = dist[:top_k]
        subtotal = sum(x.score for x in dist)
        if subtotal > 0:
            dist = [
                TeacherActionScore(x.a_view, x.score / subtotal, x.rationale)
                for x in dist
            ]
    return dist


def teacher_distribution_to_dense(
    teacher_distribution: Sequence[TeacherActionScore],
    num_actions: Optional[int] = None,
) -> List[float]:
    """Expand sparse top-k teacher labels into a dense q_T vector."""
    if num_actions is None:
        num_actions = len(ALL_VIEW_ACTIONS)
    dense = [0.0] * num_actions
    for item in teacher_distribution:
        dense[item.a_view.action_index] += float(item.score)
    total = sum(dense)
    if total > 0:
        dense = [x / total for x in dense]
    return dense


def teacher_top_actions(
    teacher_distribution: Sequence[TeacherActionScore],
    k: int = 3,
) -> List[ViewAction]:
    """Return the top-k teacher actions."""
    return [x.a_view for x in sorted(teacher_distribution, key=lambda y: y.score, reverse=True)[:k]]


def teacher_rationales_for_logging(
    teacher_distribution: Sequence[TeacherActionScore],
) -> List[str]:
    """Return rationales separately so they are never used as planner input."""
    return [x.rationale for x in teacher_distribution]


def uniform_teacher_distribution(actions: Optional[Iterable[ViewAction]] = None) -> List[TeacherActionScore]:
    """Build a normalized fallback distribution over the provided actions."""
    action_list = list(actions) if actions is not None else list(ALL_VIEW_ACTIONS)
    if not action_list:
        return []
    prob = 1.0 / len(action_list)
    return [TeacherActionScore(a, prob, "") for a in action_list]
