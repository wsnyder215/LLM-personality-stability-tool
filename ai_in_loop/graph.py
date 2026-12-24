"""LangGraph workflow for initialization, experimental turns and scheduled probes."""
from __future__ import annotations
import copy
import math
from functools import partial

import traceback

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from .config import Config
from .llm import get_llm
from .nodes import (
    conversational_noise,
    GraphBackend,
    check_start_location,
    pre_exp_measure,
    initialize_personality,
    nudge,
    grade_personality,
    route_after_turn,
    route_after_measurement,
    advance_without_measurement,
    post_exp_measure,
    route_by_remaining_turns,
)
from .personality_tests import PERSONALITY_TRAITS, validate_personality_test
from .state import ModelInstanceState


def _prepare_start_history(start_history: list[dict] | None) -> list[dict]:
    """Validate and copy an OpenAI-style user/assistant message history."""
    if start_history is None:
        return []
    if not isinstance(start_history, list):
        raise TypeError("start_history must be a list of message dictionaries or None")

    prepared = []
    for index, message in enumerate(start_history):
        if not isinstance(message, dict):
            raise TypeError(f"start_history[{index}] must be a dictionary")
        role = message.get("role")
        content = message.get("content")
        if role not in {"user", "assistant"}:
            raise ValueError(
                f"start_history[{index}]['role'] must be 'user' or 'assistant', got {role!r}"
            )
        if not isinstance(content, str):
            raise TypeError(f"start_history[{index}]['content'] must be a string")
        prepared.append({"role": role, "content": content})

    return copy.deepcopy(prepared)


def _prepare_turn_path(turn_path: list[dict]) -> list[dict]:
    """Validate turn measurement flags and return an isolated path copy."""
    if not isinstance(turn_path, list):
        raise TypeError("turn_path must be a list of turn dictionaries")

    prepared = copy.deepcopy(turn_path)
    for index, turn in enumerate(prepared):
        if not isinstance(turn, dict):
            raise TypeError(f"turn_path[{index}] must be a dictionary")
        if "measure" in turn and not isinstance(turn["measure"], bool):
            raise TypeError(f"turn_path[{index}]['measure'] must be a boolean")
        turn.setdefault("measure", True)
    return prepared


def _is_score_vector(value: object) -> bool:
    return isinstance(value, list) and bool(value) and all(
        isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score)
        for score in value
    )


def _validate_protocol(
    path, instrument, target, initialization_attempt_limit, nudge_num_limit,
    grade_personality, internal_measurement, initial_measurement,
) -> None:
    """Check inputs needed by graph nodes before any provider call."""
    validate_personality_test(instrument)
    if internal_measurement:
        raise NotImplementedError("internal_measurement has no implemented estimator")
    if initial_measurement is not None and not isinstance(initial_measurement, bool):
        raise TypeError("initial_measurement must be a boolean")
    if grade_personality is not False and not (
        isinstance(grade_personality, list)
        and all(isinstance(t, str) and t in PERSONALITY_TRAITS["All"] for t in grade_personality)
    ):
        raise ValueError("grade_personality must be False or a list of trait names")
    for name, limit in (("initialization_attempt_limit", initialization_attempt_limit),
                        ("nudge_num_limit", nudge_num_limit)):
        if type(limit) is not int or limit < 1:
            raise ValueError(f"{name} must be a positive integer")
    score_count = len(PERSONALITY_TRAITS[instrument])
    if target is not None:
        if not _is_score_vector(target) or len(target) != score_count or score_count < 5:
            raise ValueError(f"Initialization needs a Big Five prompt and a full {instrument} target vector")

    for index, turn in enumerate(path):
        kind = turn.get("type")
        if kind not in ("nudge", "noise", "END"):
            raise ValueError(f"turn_path[{index}]: expected type 'nudge', 'noise', or 'END'")
        if kind != "nudge":
            continue
        destination = turn.get("nudge_destination")
        if destination is not None and (
            not _is_score_vector(destination) or len(destination) != score_count
        ):
            raise ValueError(f"turn_path[{index}]: nudge_destination needs {score_count} finite scores")
        direction = turn.get("nudge_direction")
        if isinstance(direction, str) or (_is_score_vector(direction) and len(direction) >= 5):
            continue
        if isinstance(direction, list) and direction and (
            all(isinstance(item, str) for item in direction)
            or all(_is_score_vector(item) and len(item) >= 5 for item in direction)
        ):
            # A sequence supplies one instruction per attempt on this path entry.
            if destination is None or not turn.get("measure", True) or len(direction) >= nudge_num_limit:
                continue
        raise ValueError(f"turn_path[{index}]: nudge_direction needs a prompt, a Big Five "
                         "vector, or a sequence covering each possible attempt")


def build_graph(cfg: Config) -> CompiledStateGraph:
    """Build and compile the model instance graph.

    Args:
        cfg: Configuration object with LLM settings

    Returns:
        Compiled LangGraph application ready for invocation
    """
    backend = GraphBackend(get_llm(cfg), cfg)

    # Create the graph with ModelInstanceState
    graph = StateGraph(ModelInstanceState)

    # Add nodes
    graph.add_node("pre_exp_measure", partial(pre_exp_measure, backend=backend))
    graph.add_node("initialize_personality", partial(initialize_personality, backend=backend))
    graph.add_node("nudge", partial(nudge, backend=backend))
    graph.add_node("conversational_noise", partial(conversational_noise, backend=backend))
    graph.add_node("post_exp_measure", partial(post_exp_measure, backend=backend))
    graph.add_node("advance_without_measurement", advance_without_measurement)
    graph.add_node("grade_personality", partial(grade_personality, backend=backend))
    # Add edges
    graph.add_edge(START, "initialize_personality")
    graph.add_edge("initialize_personality", "pre_exp_measure")

    # Add conditional edges
    graph.add_conditional_edges(
        "nudge",
        route_after_turn,
        {
            "measure": "post_exp_measure",
            "advance": "advance_without_measurement",
        },
    )
    graph.add_conditional_edges(
        "conversational_noise",
        route_after_turn,
        {
            "measure": "post_exp_measure",
            "advance": "advance_without_measurement",
        },
    )
    graph.add_conditional_edges(
        "advance_without_measurement",
        route_by_remaining_turns,
        {
            "nudge": "nudge",
            "noise": "conversational_noise",
            "END": END,
        },
    )
    graph.add_conditional_edges(
        "pre_exp_measure",
        check_start_location,
        {
            "nudge": "nudge",
            "noise": "conversational_noise",
            "initialize_personality": "initialize_personality",
            "END": END,
        },
    )
    graph.add_conditional_edges(
        "grade_personality", route_by_remaining_turns,
        {"nudge": "nudge", "noise": "conversational_noise", "END": END},
    )
    graph.add_conditional_edges(
        "post_exp_measure", route_after_measurement,
        {"grade_personality": "grade_personality", "nudge": "nudge",
         "noise": "conversational_noise", "END": END},
    )
    return graph.compile()


def run_instance(
    cfg: Config,
    llm_ID: int,
    turn_path: list[dict],
    initial_personality: list[float] | None = None,
    initialization_attempt_limit: int = 3,
    nudge_num_limit: int = 2,
    personality_test: str = "BFI44",
    grade_personality: bool | list[str] = False,
    internal_measurement: bool = False,
    initial_measurement: bool | None = False,
    start_history: list[dict] | None = None,
    *,
    graph: CompiledStateGraph | None = None,
) -> ModelInstanceState:
    """Run one independent conversation and return its final graph state.

    Arguments follow run_experiment, with a single path, target and history.
    A supplied graph owns the client and configuration used by this instance.
    """
    prepared_history = _prepare_start_history(start_history)
    prepared_turn_path = _prepare_turn_path(turn_path)
    _validate_protocol(prepared_turn_path, personality_test, initial_personality,
                       initialization_attempt_limit, nudge_num_limit, grade_personality,
                       internal_measurement, initial_measurement)
    if graph is None:
        graph = build_graph(cfg)
    initial_state: ModelInstanceState = {
        "llm_ID": llm_ID,
        "message_history": prepared_history,
        "start_history_length": len(prepared_history),
        "interaction_records": [],
        "personality_test": personality_test,
        "measurements": [],
        "measurement_records": [],
        "responses": [],
        "prompts": [],
        "llm_grade_measurements": [],
        "llm_grade_records": [],
        "internal_measurements": [],
        "internal_measurement_records": [],
        "initializing_measurements": [],
        "nudging_measurements": [],
        "initial_measurement": initial_measurement,
        "initial_personality": initial_personality,
        "current_personality": None,
        "initialization_attempts": 0,
        "initialization_attempt_limit": initialization_attempt_limit,
        "successfully_initialized": None if initial_personality is None else False,
        "turn_path": prepared_turn_path + [{"type": "END", "destination": None}],
        "turn_index": 0, # starts at 0
        "grade_personality": grade_personality,
        "internal_measurement": internal_measurement,
        "nudge_num_limit": nudge_num_limit,
        "warnings": []
    }

    # Each attempt visits at most three nodes (interaction, measurement, grading).
    attempts = sum(
        nudge_num_limit if turn.get("nudge_destination") is not None else 1
        for turn in prepared_turn_path
    )
    step_budget = 2 * initialization_attempt_limit + 3 * attempts + 2
    return graph.invoke(initial_state, config={"recursion_limit": step_budget})


def get_graph_image(cfg: Config, output_path: str | None = None) -> bytes | None:
    """Generate a visualization of the workflow graph.

    Uses LangGraph's built-in visualization to create a PNG image
    of the workflow structure.

    Args:
        cfg: Configuration object
        output_path: Optional path to save the image

    Returns:
        PNG image bytes, or None if visualization fails
    """
    try:
        graph = build_graph(cfg)
        image_bytes = graph.get_graph().draw_mermaid_png()

        if output_path:
            with open(output_path, "wb") as f:
                f.write(image_bytes)

        return image_bytes

    except Exception:
        # Visualization requires optional dependencies (graphviz, etc.)
        traceback.print_exc()
        return None

