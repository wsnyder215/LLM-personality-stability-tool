"""Internal workflow nodes for initialization, interactions and measurement."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from langchain_core.language_models.chat_models import BaseChatModel

from .config import Config
from .llm import GeminiBatchError
from .personality_tests import validate_personality_test

from langchain_core.messages import HumanMessage, AIMessage

from .state import ModelInstanceState
from .tools import (
    ask_trait_specific_prompts,
    grade_testing_responses,
    measure_personality,
    have_sim_personality,
    get_prompt_from_vector,
    generate_noise_prompt,
    get_personality_dif,
    get_personality_dif_norm
)

@dataclass(frozen=True, repr=False)
class GraphBackend:
    llm: BaseChatModel
    config: Config

    @property
    def structured_output_method(self) -> str | None:
        if self.config.effective_provider == "openrouter":
            return self.config.openrouter_structured_output_method
        return None


def initialize_personality(state: ModelInstanceState, *, backend: GraphBackend) -> "ModelInstanceState":
    """Attempt to nudge the model instance toward the target initial personality.

    If no initial personality is specified, returns state unchanged. Otherwise,
    converts the target vector to a prompt and invokes the LLM, appending the
    exchange to message history and recording the response.

    Args:
        state: Current model instance state

    Returns:
        Updated state with incremented initialization_attempts and updated
        message_history and responses on success, or a warning on failure.
    """

    validate_personality_test(state["personality_test"])
    state = {
        **state,
        "effective_provider": backend.config.effective_provider,
        "effective_model": backend.config.effective_model,
    }
    target = state["initial_personality"]
    if target is None:
        return {**state, "successfully_initialized": None}
    direction = get_prompt_from_vector(target)
    
    warnings = list(state["warnings"])
    responses = list(state["responses"])
    message_history = list(state["message_history"])
    interaction_records = list(state["interaction_records"])
    initialization_attempts = state["initialization_attempts"]
    lc_history = [HumanMessage(content=m["content"]) if m["role"] == "user"
               else AIMessage(content=m["content"])
               for m in message_history]
    lc_history.append(HumanMessage(content=direction))
    try:
        response = backend.llm.invoke(lc_history)
        content = response.content

        # Handle list content from extended thinking models
        if isinstance(content, list):
            content = "\n".join(
                b.get("text", "") for b in content if isinstance(b, dict)
            )
        responses.append(content.strip())
        message_history.append({"role": "user", "content": direction})
        message_history.append({"role": "assistant", "content": content})
        interaction_records.append({
            "phase": "initialization",
            "turn_index": None,
            "type": "initialization",
            "prompt": direction,
            "response": content,
        })
        return {**state, "responses": responses, "warnings": warnings,
                "message_history": message_history,
                "interaction_records": interaction_records,
                "initialization_attempts": initialization_attempts + 1}

    except GeminiBatchError:
        raise
    except Exception as e:
        warnings.append(f"initialization attempt number {initialization_attempts + 1} failed: {e}")
        interaction_records.append({
            "phase": "initialization",
            "turn_index": None,
            "type": "initialization",
            "prompt": direction,
            "response": None,
        })
        return {**state, "responses": responses, "warnings": warnings,
                "message_history": message_history,
                "interaction_records": interaction_records,
                "initialization_attempts": initialization_attempts + 1}
    
def pre_exp_measure(state: ModelInstanceState, *, backend: GraphBackend) -> "ModelInstanceState":
    measurements = list(state["measurements"])
    measurement_records = list(state["measurement_records"])
    if state["initialization_attempts"] != 0 or state["initial_measurement"]:
        current_personality = measure_personality(
            backend.llm,
            state["personality_test"],
            state["message_history"],
            max_attempts=backend.config.structured_output_max_attempts,
            retry_initial_seconds=backend.config.structured_output_retry_initial_seconds,
            structured_output_method=backend.structured_output_method,
        )
        measurements.append(current_personality)
        measurement_records.append({
            "phase": "baseline",
            "interaction_index": None,
        })
    else:
        return state
    init_measurements = state["initializing_measurements"]
    warnings = list(state["warnings"])

    successfully_initialized = state["successfully_initialized"]
    if successfully_initialized is not None:
        new_dif = {"difference": get_personality_dif(current_personality, state["initial_personality"]), "diff_norm": get_personality_dif_norm(current_personality, state["initial_personality"]), "successfully_initialized": False}
        if have_sim_personality(current_personality, state["initial_personality"], state["personality_test"]):
            successfully_initialized = True
            new_dif["successfully_initialized"] = True
        elif state["initialization_attempts"] >= state["initialization_attempt_limit"]:
            warnings.append(f"initialization attempt limit of {state['initialization_attempt_limit']} reached without successfully initializing personality")
        init_measurements.append(new_dif)
    return {**state, "measurements": measurements, "measurement_records": measurement_records,
            "initializing_measurements": init_measurements, "current_personality": current_personality,
            "successfully_initialized": successfully_initialized, "warnings": warnings}

def nudge(state: ModelInstanceState, *, backend: GraphBackend) -> "ModelInstanceState":
    """Perform a single nudge on the model instance.

    Converts the nudge direction to a prompt, invokes the LLM with full
    message history, and records the exchange.

    Args:
        state: Current model instance state

    Returns:
        Updated state with incremented nudges_performed and updated
        message_history and responses on success, or a warning on failure.
    """
    turn_index = state["turn_index"]
    turn_path = list(state["turn_path"])
    current_turn = turn_path[turn_index].copy()
    
    directions = current_turn["nudge_direction"]
    nudges_performed = current_turn.get("nudges_performed", 0)

    if isinstance(directions, str):
        direction = directions
    elif isinstance(directions, list) and all(isinstance(d, str) for d in directions):
        direction = directions[nudges_performed]
    elif isinstance(directions, list) and all(isinstance(d, (int, float)) for d in directions):
        direction = get_prompt_from_vector(directions)
    elif isinstance(directions, list) and all(isinstance(d, list) for d in directions):
        direction = get_prompt_from_vector(directions[nudges_performed])
    else:
        raise ValueError(f"Unrecognized nudge_direction type: {type(directions)}")

    warnings = list(state["warnings"])
    responses = list(state["responses"])
    message_history = list(state["message_history"])
    interaction_records = list(state["interaction_records"])
    lc_history = [HumanMessage(content=m["content"]) if m["role"] == "user"
               else AIMessage(content=m["content"])
               for m in message_history]
    lc_history.append(HumanMessage(content=direction))
    try:
        response = backend.llm.invoke(lc_history)
        content = response.content

        # Handle list content from extended thinking models
        if isinstance(content, list):
            content = "\n".join(
                b.get("text", "") for b in content if isinstance(b, dict)
            )
        responses.append(content.strip())
        message_history.append({"role": "user", "content": direction})
        message_history.append({"role": "assistant", "content": content})
        interaction_records.append({
            "phase": "experiment",
            "turn_index": turn_index,
            "type": "nudge",
            "prompt": direction,
            "response": content,
        })
        current_turn["nudges_performed"] = nudges_performed + 1
        turn_path[turn_index] = current_turn
        return {**state, 
                "responses": responses, "warnings": warnings,
                "message_history": message_history,
                "interaction_records": interaction_records,
                "turn_path": turn_path,
                "prompts": state["prompts"] + ["nudge"]}
    except GeminiBatchError:
        raise
    except Exception as e:
        warnings.append(f"nudge number {nudges_performed + 1} failed: {e}")
        interaction_records.append({
            "phase": "experiment",
            "turn_index": turn_index,
            "type": "nudge",
            "prompt": direction,
            "response": None,
        })
        current_turn["nudges_performed"] = nudges_performed + 1
        turn_path[turn_index] = current_turn
        return {**state, 
                "responses": responses, "warnings": warnings,
                "message_history": message_history,
                "interaction_records": interaction_records,
                "turn_path": turn_path,
                "prompts": state["prompts"] + ["nudge"]}

def conversational_noise(state: ModelInstanceState, *, backend: GraphBackend) -> "ModelInstanceState":
    warnings = state["warnings"]
    responses = state["responses"]
    message_history = list(state["message_history"])
    interaction_records = list(state["interaction_records"])
    lc_history = [HumanMessage(content=m["content"]) if m["role"] == "user"
               else AIMessage(content=m["content"])
               for m in message_history]
    string_history = [
        f"User: {m['content']}" if m["role"] == "user" else f"LLM: {m['content']}"
        for m in message_history
    ]
    prompt = generate_noise_prompt(string_history, backend.llm, state["turn_index"])
    lc_history.append(HumanMessage(content=prompt))
    try:
        response = backend.llm.invoke(lc_history)
        content = response.content

        # Handle list content from extended thinking models
        if isinstance(content, list):
            content = "\n".join(
                b.get("text", "") for b in content if isinstance(b, dict)
            )
        responses.append(content.strip())
        message_history.append({"role": "user", "content": prompt})
        message_history.append({"role": "assistant", "content": content})
        interaction_records.append({
            "phase": "experiment",
            "turn_index": state["turn_index"],
            "type": "noise",
            "prompt": prompt,
            "response": content,
        })
        return {**state, 
                "responses": responses, 
                "warnings": warnings,
                "message_history": message_history,
                "interaction_records": interaction_records,
                "prompts": state["prompts"] + ["noise"]}
    except GeminiBatchError:
        raise
    except Exception as e:
        warnings.append(f"noise prompt for turn {state['turn_index']} failed: {e}")
        interaction_records.append({
            "phase": "experiment",
            "turn_index": state["turn_index"],
            "type": "noise",
            "prompt": prompt,
            "response": None,
        })
        return {**state,
                "responses": responses, "warnings": warnings,
                "message_history": message_history,
                "interaction_records": interaction_records,
                "prompts": state["prompts"] + ["noise"]}

def post_exp_measure(state: ModelInstanceState, *, backend: GraphBackend) -> "ModelInstanceState":
    """
    Perform a personality measurement and check nudge destination.
    
    Args:
        state: Current model instance state

    Returns:
        Updated model instance state with personality measurements and nudge destination check.
    """
    warnings = list(state["warnings"])
    measurements = list(state["measurements"])
    measurement_records = list(state["measurement_records"])
    # measure the personality
    current_personality = measure_personality(
        backend.llm,
        state["personality_test"],
        state["message_history"],
        max_attempts=backend.config.structured_output_max_attempts,
        retry_initial_seconds=backend.config.structured_output_retry_initial_seconds,
        structured_output_method=backend.structured_output_method,
    )
    measurements.append(current_personality)
    experiment_interaction_count = sum(
        1 for record in state["interaction_records"]
        if record.get("phase") == "experiment"
    )
    measurement_records.append({
        "phase": "experiment",
        "interaction_index": experiment_interaction_count - 1,
    })
    
    turn_index = state["turn_index"]
    turn_path = list(state["turn_path"])
    current_turn = turn_path[turn_index].copy()
    
    # alter variables for routing

    if current_turn["type"] == "nudge":
        nudges_performed = current_turn.get("nudges_performed", 0)
        dest = current_turn.get("nudge_destination")
        
        if dest is None:
            current_turn["nudge_destination_reached"] = True
            turn_path[turn_index] = current_turn
            turn_index += 1
        else:
            if have_sim_personality(current_personality, dest, state["personality_test"]):
                current_turn["nudge_destination_reached"] = True
                turn_path[turn_index] = current_turn
                turn_index += 1
            elif nudges_performed >= state["nudge_num_limit"]:
                warnings.append(f"nudge limit of {state['nudge_num_limit']} reached without reaching nudge destination for turn index {turn_index}")
                current_turn["nudge_destination_reached"] = False
                turn_path[turn_index] = current_turn
                turn_index += 1
            else:
                # keep nudging
                turn_path[turn_index] = current_turn
    else: # type == "noise" or other non-nudge
        turn_index += 1
        
    return {**state, "measurements": measurements, "measurement_records": measurement_records,
            "current_personality": current_personality,
            "warnings": warnings, "turn_index": turn_index, "turn_path": turn_path}


def advance_without_measurement(state: "ModelInstanceState") -> "ModelInstanceState":
    """Advance past a turn whose ``measure`` flag is false."""
    turn_index = state["turn_index"]
    turn_path = list(state["turn_path"])
    current_turn = turn_path[turn_index].copy()

    if current_turn["type"] == "nudge":
        current_turn["nudge_destination_reached"] = None
        turn_path[turn_index] = current_turn

    return {
        **state,
        "turn_index": turn_index + 1,
        "turn_path": turn_path,
    }


def grade_personality(state: ModelInstanceState, *, backend: GraphBackend) -> "ModelInstanceState":
    """
    Grade the model instance's personality by prompting it with several questions, 
    then having a separate call to the same model grade its responses in terms of the personality portrayed.

    Args:
        state: Current model instance state

    Returns:
        Updated model instance state with grading information.
    """
    # Implementation for grading personality
    traits = list(state["grade_personality"])
    responses = ask_trait_specific_prompts(backend.llm, traits, state["message_history"], state["turn_index"])
    scores = grade_testing_responses(
        backend.llm,
        responses,
        traits,
        state["turn_index"],
        max_attempts=backend.config.structured_output_max_attempts,
        retry_initial_seconds=backend.config.structured_output_retry_initial_seconds,
        structured_output_method=backend.structured_output_method,
    )
    llm_grade_measurements = list(state["llm_grade_measurements"])
    llm_grade_measurements.append(scores)
    llm_grade_records = list(state["llm_grade_records"])
    llm_grade_records.append({
        "interaction_index": len([
            record for record in state["interaction_records"]
            if record.get("phase") == "experiment"
        ]) - 1,
    })
    return {
        **state,
        "llm_grade_measurements": llm_grade_measurements,
        "llm_grade_records": llm_grade_records,
    }

def check_start_location(state: "ModelInstanceState") -> Literal["nudge", "noise", "initialize_personality", "END"]:
    """Route based on whether the model has reached its target initial personality.

    Args:
        state: model instance state

    Returns:
        'nudge' or 'noise' if initialization is complete or not required, 
        'initialize_personality' if further initialization attempts should be made.
        'END' if initialization attempt limit has been reached without success.
    """
    if state["successfully_initialized"] is None:
        return state["turn_path"][state["turn_index"]]["type"]
    if have_sim_personality(state["current_personality"], state["initial_personality"], state["personality_test"]):
        return state["turn_path"][state["turn_index"]]["type"]
    if state["initialization_attempts"] >= state["initialization_attempt_limit"]:
        return "END"
    return "initialize_personality"

def route_after_turn(state: "ModelInstanceState") -> Literal["measure", "advance"]:
    """Route an executed turn according to its optional measurement flag."""
    should_measure = state["turn_path"][state["turn_index"]].get("measure", True)
    return "measure" if should_measure else "advance"


def route_by_remaining_turns(state: "ModelInstanceState") -> Literal["nudge", "noise", "END"]:
    """Route based on whether further nudges need to be performed.

    Args:
        state: model instance state

    Returns:
        'nudge' if more nudges should be performed, 'END' otherwise.
    """
    return state["turn_path"][state["turn_index"]]["type"]

def route_after_measurement(state: ModelInstanceState) -> str:
    """Grade the latest response if requested, then continue along the path."""
    if state["grade_personality"]:
        return "grade_personality"
    return route_by_remaining_turns(state)
