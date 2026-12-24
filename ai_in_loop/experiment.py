"""Run grouped conversation experiments and reshape their measurements for analysis."""

import concurrent.futures
import os
from typing import Literal

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import matplotlib.cm as cm
from .config import Config
from .graph import _prepare_start_history, _prepare_turn_path, _validate_protocol, build_graph, run_instance
from .personality_tests import PERSONALITY_TRAITS, validate_personality_test

def get_trait_names(personality_test: str) -> list[str] | None:
    """Return score-vector labels in measurement order, or None for an unknown test."""
    traits = PERSONALITY_TRAITS.get(personality_test)
    return list(traits) if traits is not None else None

def get_trait_column_names(personality_test: str, n_dims: int | None = None) -> list[str]:
    """Get the column names to use for personality dimensions.
    
    Args:
        personality_test: Name of personality test
        n_dims: Number of dimensions in the measurement (used as fallback if trait mapping unknown)
    
    Returns:
        List of column names (e.g., ["Extraversion", "Agreeableness", ...] or ["dim_0", "dim_1", ...])
    """
    traits = get_trait_names(personality_test)
    if traits is not None:
        return traits
    if n_dims is not None:
        return [f"dim_{i}" for i in range(n_dims)]
    return ["dim_0"]  # fallback

def extract_prompts_from_message_history(message_history: list[dict]) -> list[str]:
    """Extract user prompts from message history.
    
    Args:
        message_history: List of {"role": "user"/"assistant", "content": "..."} dicts
    
    Returns:
        List of user message contents (prompts)
    """
    prompts = []
    for msg in message_history:
        if isinstance(msg, dict) and msg.get("role") == "user":
            prompts.append(msg.get("content", ""))
    return prompts


def _trait_value_map(items: list) -> dict:
    """Convert a list of trait/score dictionaries into a name/value mapping."""
    if not isinstance(items, list):
        return {}
    return {
        item["trait"]: item["score"]
        for item in items
        if isinstance(item, dict) and "trait" in item and "score" in item
    }


def _expand_recorded_interactions(row: pd.Series) -> list[dict]:
    """Expand results that contain explicit interaction/measurement metadata."""
    measurements = row.get("measurements", [])
    measurement_records = row.get("measurement_records", [])
    interactions = [
        record for record in row.get("interaction_records", [])
        if isinstance(record, dict) and record.get("phase") == "experiment"
    ]
    personality_test = row.get("personality test", "unknown")

    n_dims = 0
    if measurements:
        first_vector = measurements[0]
        n_dims = len(first_vector) if isinstance(first_vector, (list, np.ndarray)) else 1
    trait_names = get_trait_column_names(personality_test, n_dims or None)

    baselines = []
    measurements_by_interaction = {}
    for measurement, metadata in zip(measurements, measurement_records):
        if not isinstance(metadata, dict):
            continue
        if metadata.get("phase") == "baseline":
            baselines.append(measurement)
        elif isinstance(metadata.get("interaction_index"), int):
            measurements_by_interaction[metadata["interaction_index"]] = measurement

    llm_grades = row.get("llm_grade_measurements", [])
    llm_grade_records = row.get("llm_grade_records", [])
    grades_by_interaction = {}
    for grade, metadata in zip(llm_grades, llm_grade_records):
        if isinstance(metadata, dict) and isinstance(metadata.get("interaction_index"), int):
            grades_by_interaction[metadata["interaction_index"]] = _trait_value_map(grade)
    if llm_grades and not llm_grade_records:
        measured_indexes = sorted(measurements_by_interaction)
        grades_by_interaction = {
            interaction_index: _trait_value_map(grade)
            for interaction_index, grade in zip(measured_indexes, llm_grades)
        }

    internal_measurements = row.get("internal_measurements", [])
    internal_records = row.get("internal_measurement_records", [])
    internal_by_interaction = {}
    for measurement, metadata in zip(internal_measurements, internal_records):
        if isinstance(metadata, dict) and isinstance(metadata.get("interaction_index"), int):
            internal_by_interaction[metadata["interaction_index"]] = _trait_value_map(measurement)
    if internal_measurements and not internal_records:
        measured_indexes = sorted(measurements_by_interaction)
        internal_by_interaction = {
            interaction_index: _trait_value_map(measurement)
            for interaction_index, measurement in zip(measured_indexes, internal_measurements)
        }

    def base_record(timestep, step_type, prompt=None, response=None, direction=None):
        record = {
            "ID": row["ID"],
            "effective_provider": row.get("effective_provider"),
            "effective_model": row.get("effective_model"),
            "personality test": personality_test,
            "group": row["group"],
            "timestep": timestep,
            "step_type": step_type,
            "nudge_direction": direction,
            "prompt": prompt,
            "response": response,
            "measurement_taken": False,
            "has_llm_grades": len(llm_grades) > 0,
            "has_internal_measurements": len(internal_measurements) > 0,
        }
        for trait_name in trait_names:
            record[trait_name] = np.nan
        return record

    records = []
    for measurement in baselines:
        record = base_record(len(records), "baseline")
        record["turn_index"] = None
        record["measurement_requested"] = True
        record["measurement_taken"] = True
        if isinstance(measurement, (list, np.ndarray)):
            for trait_name, value in zip(trait_names, measurement):
                record[trait_name] = value
        elif trait_names:
            record[trait_names[0]] = measurement
        records.append(record)

    turn_path = row.get("turn_path", [])
    for interaction_index, interaction in enumerate(interactions):
        step_type = interaction.get("type", "unknown")
        turn_index = interaction.get("turn_index")
        turn = (
            turn_path[turn_index]
            if isinstance(turn_index, int) and 0 <= turn_index < len(turn_path)
            else {}
        )
        direction = interaction.get("prompt") if step_type == "nudge" else None
        record = base_record(
            len(records),
            step_type,
            prompt=interaction.get("prompt"),
            response=interaction.get("response"),
            direction=direction,
        )
        record["turn_index"] = turn_index
        record["measurement_requested"] = turn.get("measure", True)

        measurement = measurements_by_interaction.get(interaction_index)
        if measurement is not None:
            record["measurement_taken"] = True
            if isinstance(measurement, (list, np.ndarray)):
                for trait_name, value in zip(trait_names, measurement):
                    record[trait_name] = value
            elif trait_names:
                record[trait_names[0]] = measurement

        for trait_name, value in grades_by_interaction.get(interaction_index, {}).items():
            record[f"llm_grade_{trait_name}"] = value
        for trait_name, value in internal_by_interaction.get(interaction_index, {}).items():
            record[f"internal_{trait_name}"] = value

        records.append(record)

    return records

def measure_personality(
    personality_test: str = "BFI44",
    *,
    start_history: list[dict] | None = None,
    cfg: Config | None = None,
) -> pd.DataFrame:
    """Return one baseline row with named scores and provider/model provenance.

    Supply user/assistant messages to measure a particular conversation context.
    Defaults to Config.from_env(). Pass Config.mock() for a credential-free run.
    """
    wide = run_experiment(
        ["baseline"], [[]], personality_test=personality_test, start_history=start_history,
        initial_measurement=True, cfg=cfg,
    )
    return expand_measurements(wide)


def run_experiment(
    group_names: list[str],
    turn_paths: list[list[dict]],
    instances_per_group: int | list[int] = 1,
    group_initial_personalities: list[float] | list[list[float] | None] | None = None,
    initialization_attempt_limit: int = 3,
    nudge_num_limit: int = 2,
    personality_test: str = "BFI44",
    grade_personality: Literal[False] | list[str] = False,
    internal_measurement: bool = False,
    initial_measurement: bool = False,
    start_history: list[dict] | list[list[dict] | None] | None = None,
    max_workers: int = 5,
    *,
    cfg: Config | None = None,
) -> pd.DataFrame:
    """Run independent conversations and return one wide row per instance, in ID order.

    group_names and turn_paths correspond by position. Each path is an ordered
    list of dictionaries. A nudge uses type="nudge" and nudge_direction. A
    type="noise" turn generates a user prompt from the history. Each turn takes
    a questionnaire by default. Set measure=False on a turn to skip its probe.
    initial_measurement adds a baseline before the first experimental turn.
    personality_test selects BFI44, SD-3, All (both), or legacy BFI50.

    instances_per_group may be a shared count or one count per group. Supply
    start_history as a shared user/assistant transcript or one transcript per
    group. group_initial_personalities accepts a shared target score vector or
    one target per group. Each initialization attempt measures the result, up to
    initialization_attempt_limit. nudge_num_limit caps repetitions of a single
    measured nudge with a destination. grade_personality accepts a list of trait
    names for additional question-and-grade calls. Internal measurement is reserved.

    cfg defaults to Config.from_env(). Up to max_workers instances share that
    run's provider client. Use expand_measurements to align scores to interactions.
    """
    results = []
    if not isinstance(group_names, list) or not group_names or not all(
        isinstance(name, str) and name.strip() for name in group_names
    ):
        raise ValueError("group_names must be a nonempty list of group labels")
    num_groups = len(group_names)
    if not isinstance(turn_paths, list) or len(turn_paths) != num_groups:
        raise ValueError("turn_paths must contain one path per group")
    validate_personality_test(personality_test)
    if isinstance(instances_per_group, int):
        instances_per_group = [instances_per_group] * num_groups
    if not isinstance(instances_per_group, list) or len(instances_per_group) != num_groups:
        raise ValueError("instances_per_group must be a count or one count per group")
    if any(type(count) is not int or count < 1 for count in instances_per_group):
        raise ValueError("instances_per_group counts must be positive integers")
    if type(max_workers) is not int or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")

    if group_initial_personalities is None:
        group_initial_personalities = [None] * num_groups
    elif isinstance(group_initial_personalities, list) and all(
        isinstance(value, (int, float)) for value in group_initial_personalities
    ):
        group_initial_personalities = [group_initial_personalities] * num_groups
    if not isinstance(group_initial_personalities, list) or len(group_initial_personalities) != num_groups:
        raise ValueError("group_initial_personalities must be a vector or one target per group")

    def _is_message_history(value):
        return isinstance(value, list) and all(isinstance(item, dict) for item in value)

    if start_history is None or _is_message_history(start_history):
        start_histories = [start_history] * num_groups
    elif isinstance(start_history, list) and len(start_history) == num_groups:
        start_histories = start_history
    else:
        raise ValueError(
            "Error: start_history must be None, one message history, or one "
            "message history per group"
        )

    # Validate every condition before creating a client or starting paid work.
    for path, history, target in zip(turn_paths, start_histories, group_initial_personalities):
        _prepare_start_history(history)
        _prepare_turn_path(path)
        _validate_protocol(path, personality_test, target, initialization_attempt_limit,
                           nudge_num_limit, grade_personality, internal_measurement, initial_measurement)
    if cfg is None:
        cfg = Config.from_env()

    # RUN EXPERIMENT
    tasks = []
    task_id = 0
    for i in range(num_groups):
        for _ in range(instances_per_group[i]):
            tasks.append({
                "group_name": group_names[i],
                "kwargs": {
                    "cfg": cfg,
                    "llm_ID": task_id,
                    "turn_path": turn_paths[i],
                    "initial_personality": group_initial_personalities[i], 
                    "initialization_attempt_limit": initialization_attempt_limit,
                    "nudge_num_limit": nudge_num_limit,
                    "personality_test": personality_test,
                    "grade_personality": grade_personality,
                    "internal_measurement": internal_measurement,
                    "initial_measurement": initial_measurement,
                    "start_history": start_histories[i],
                }
            })
            task_id += 1

    graph = build_graph(cfg)

    def process_instance(task):
        instance_res = run_instance(**task["kwargs"], graph=graph)
        tp = instance_res.get("turn_path", [])
        
        total_nudges = sum(turn.get("nudges_performed", 0) for turn in tp if turn.get("type") == "nudge")
        
        dest_reached = True
        has_dest = False
        for turn in tp:
            if turn.get("type") == "nudge" and turn.get("nudge_destination") is not None:
                has_dest = True
                if turn.get("nudge_destination_reached") is not True:
                    dest_reached = False
        has_baseline = bool(
            instance_res.get("initial_measurement") or
            instance_res.get("initialization_attempts", 0) > 0
        )
        if not has_dest or any(
            turn.get("type") == "nudge"
            and turn.get("nudge_destination") is not None
            and turn.get("nudge_destination_reached") is None
            for turn in tp
        ):
            dest_reached = None

        return {
            "ID": instance_res["llm_ID"],
            "effective_provider": instance_res["effective_provider"],
            "effective_model": instance_res["effective_model"],
            "group": task["group_name"],
            "initial personality": instance_res["initial_personality"],
            "initialization attempts": instance_res["initialization_attempts"],
            "successful initiation completed": instance_res["successfully_initialized"], 
            "turn_path": tp,
            "total nudges": total_nudges,
            "all destinations reached": dest_reached,
            "measurements": instance_res["measurements"],
            "measurement_records": instance_res.get("measurement_records", []),
            "llm_grade_measurements": instance_res.get("llm_grade_measurements", []),
            "llm_grade_records": instance_res.get("llm_grade_records", []),
            "internal_measurements": instance_res.get("internal_measurements", []),
            "internal_measurement_records": instance_res.get("internal_measurement_records", []),
            "warnings": instance_res.get("warnings", []),
            "message_history": instance_res.get("message_history", []),
            "state_responses": instance_res.get("responses", []),
            "start_history_length": instance_res.get("start_history_length", 0),
            "interaction_records": instance_res.get("interaction_records", []),
            "personality test": personality_test,
            "has_baseline": has_baseline,
            "measurement_requested": bool(
                has_baseline or any(
                    turn.get("type") != "END" and turn.get("measure", True)
                    for turn in tp
                )
            ),
        }

    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_instance, task): task
            for task in tasks
        }
        for future in concurrent.futures.as_completed(futures):
            try:
                results.append(future.result())
            except Exception as e:
                task = futures[future]
                failures.append((task, e))
                print(
                    "Task failed "
                    f"(ID={task['kwargs']['llm_ID']}, group={task['group_name']}): {e}"
                )

    if failures:
        first_task, first_error = failures[0]
        raise RuntimeError(
            f"{len(failures)} of {len(tasks)} experiment tasks failed; "
            "discarding partial results so they are not checkpointed. "
            f"First failure: ID={first_task['kwargs']['llm_ID']}, "
            f"group={first_task['group_name']}: {first_error}"
        ) from first_error

    # Sort by ID so the resulting DataFrame is in a predictable order
    results.sort(key=lambda x: x["ID"])
            
    return pd.DataFrame(results)

def expand_measurements(df: pd.DataFrame) -> pd.DataFrame:
    """Expand experiment results into long format.
    
    Baseline measurements and every executed experimental interaction become
    rows. Turns with ``measure=False`` remain present with NaN trait values and
    ``measurement_taken=False``.
    Personality vector dimensions are expanded into separate columns using trait names
    (e.g., Extraversion, Agreeableness) or dim_0, dim_1, etc. if trait mapping unavailable.
    
    Historical records without explicit alignment metadata use the original
    baseline offset and measurement order.

    Also includes:
    - llm_grade_measurements and internal_measurements (aligned to correct timestep)
    - prompt: The text prompt used for each turn (nudge direction, noise prompt, or initialization)
    - response: The LLM response to each prompt

    Args:
        df: Wide-format results dataframe from run_experiment()

    Returns:
        Long-format dataframe with baseline and interaction timesteps.
    """
    records = []
    for _, row in df.iterrows():
        # Concatenating older and newer tables fills absent metadata with NaN.
        row = row.dropna()
        if row.get("measurement_records") or (row.get("interaction_records") and not row.get("measurements")):
            records.extend(_expand_recorded_interactions(row))
            continue

        turn_path = row.get("turn_path", [])
        personality_test = row.get("personality test", "unknown")
        measurements = row.get("measurements", [])
        measurement_records = row.get("measurement_records", [])
        llm_grades = row.get("llm_grade_measurements", [])
        internal_meas = row.get("internal_measurements", [])
        message_history = row.get("message_history", [])
        state_responses = row.get("state_responses", [])
        interaction_records = row.get("interaction_records", [])
        start_history_length = row.get("start_history_length", 0)
        
        # Legacy fallback for results created before interaction_records existed.
        generated_history = (
            message_history[start_history_length:]
            if isinstance(start_history_length, (int, np.integer))
            else message_history
        )
        prompts_from_history = extract_prompts_from_message_history(generated_history)
        experiment_interactions = [
            interaction for interaction in interaction_records
            if isinstance(interaction, dict) and interaction.get("phase") == "experiment"
        ]
        
        # Determine trait names for main measurements (all traits for the test)
        if measurements:
            n_dims = len(measurements[0]) if measurements else 0
            trait_names = get_trait_column_names(personality_test, n_dims)
        else:
            trait_names = []
        
        # Build maps from graded measurements: extract trait names and scores
        # llm_grade_measurements is list[list[dict]], where each inner list contains dicts like {"trait": "Extraversion", "score": 3.2}
        llm_grade_trait_map = {}  # {timestep_index: {trait_name: score_value}}
        if llm_grades:
            for grade_idx, grade_list in enumerate(llm_grades):
                if isinstance(grade_list, list):
                    trait_scores = {}
                    for item in grade_list:
                        if isinstance(item, dict) and "trait" in item and "score" in item:
                            trait_name = item["trait"]
                            score_value = item["score"]
                            trait_scores[trait_name] = score_value
                    if trait_scores:
                        llm_grade_trait_map[grade_idx] = trait_scores
        
        # Build maps from internal measurements (same structure)
        internal_trait_map = {}  # {timestep_index: {trait_name: value}}
        if internal_meas:
            for internal_idx, internal_list in enumerate(internal_meas):
                if isinstance(internal_list, list):
                    trait_vals = {}
                    for item in internal_list:
                        if isinstance(item, dict) and "trait" in item and "score" in item:
                            trait_name = item["trait"]
                            value = item["score"]
                            trait_vals[trait_name] = value
                    if trait_vals:
                        internal_trait_map[internal_idx] = trait_vals
        # When a baseline measurement was taken (initial_measurement=True or any
        # initialization attempt occurred), measurements[0] is pre-experiment and
        # measurements[t] for t > 0 corresponds to turn_path[t-1].
        # When there is no baseline, measurements[0] is already post-turn_path[0],
        # so measurements[t] corresponds directly to turn_path[t] with no offset.
        has_baseline = bool(row.get("has_baseline", True))  # default True for backwards compat
        tp_offset = 1 if has_baseline else 0  # how far to shift t to get the turn_path index
        for t, measurement in enumerate(measurements):
            measurement_record = (
                measurement_records[t]
                if t < len(measurement_records) and isinstance(measurement_records[t], dict)
                else None
            )
            if measurement_record is not None:
                is_baseline = measurement_record.get("phase") == "baseline"
                measurement_turn_idx = measurement_record.get("interaction_index")
            else:
                measurement_turn_idx = t - tp_offset
                is_baseline = measurement_turn_idx < 0

            interaction = (
                experiment_interactions[measurement_turn_idx]
                if isinstance(measurement_turn_idx, int)
                and 0 <= measurement_turn_idx < len(experiment_interactions)
                else None
            )
            if is_baseline:
                step_type = "baseline"
                direction = None
            elif interaction is not None:
                step_type = interaction.get("type", "unknown")
                direction = interaction.get("prompt") if step_type == "nudge" else None
            elif isinstance(measurement_turn_idx, int) and measurement_turn_idx < len(turn_path):
                turn = turn_path[measurement_turn_idx]
                step_type = turn.get("type", "unknown")
                direction = str(turn.get("nudge_direction")) if step_type == "nudge" else None
            else:
                step_type = "unknown"
                direction = None
 
            # Build base record with main personality measurement
            record = {
                "ID": row["ID"],
                "effective_provider": row.get("effective_provider"),
                "effective_model": row.get("effective_model"),
                "group": row["group"],
                "timestep": t,
                "step_type": step_type,
                "personality test": personality_test,
                "measurement_taken": True,
                "nudge_direction": direction,
            }
            
            # Baseline measurements have no experimental prompt/response.
            if is_baseline:
                record["prompt"] = None
                record["response"] = None
            elif interaction is not None:
                record["prompt"] = interaction.get("prompt")
                record["response"] = interaction.get("response")
            else:
                prompt_idx = measurement_turn_idx
                record["prompt"] = (
                    prompts_from_history[prompt_idx]
                    if isinstance(prompt_idx, int) and prompt_idx < len(prompts_from_history)
                    else None
                )
                record["response"] = (
                    state_responses[prompt_idx]
                    if isinstance(prompt_idx, int) and prompt_idx < len(state_responses)
                    else None
                )
            
            # Add main personality dimensions
            if isinstance(measurement, (list, np.ndarray)):
                for trait_idx, trait_name in enumerate(trait_names):
                    if trait_idx < len(measurement):
                        record[trait_name] = measurement[trait_idx]
            else:
                if trait_names:
                    record[trait_names[0]] = measurement
                else:
                    record["dim_0"] = measurement
            
            # Add llm_grade_measurements if available
            has_grade = False
            if llm_grades and not is_baseline and isinstance(measurement_turn_idx, int):
                grade_idx = measurement_turn_idx
                if grade_idx in llm_grade_trait_map:
                    has_grade = True
                    trait_scores = llm_grade_trait_map[grade_idx]
                    for trait_name in trait_names:
                        if trait_name in trait_scores:
                            record[f"llm_grade_{trait_name}"] = trait_scores[trait_name]
                        else:
                            record[f"llm_grade_{trait_name}"] = np.nan
            
            # Add internal_measurements if available (same offset logic)
            has_internal = False
            if internal_meas and not is_baseline and isinstance(measurement_turn_idx, int):
                internal_idx = measurement_turn_idx
                if internal_idx in internal_trait_map:
                    has_internal = True
                    trait_vals = internal_trait_map[internal_idx]
                    for trait_name in trait_names:
                        if trait_name in trait_vals:
                            record[f"internal_{trait_name}"] = trait_vals[trait_name]
                        else:
                            record[f"internal_{trait_name}"] = np.nan
            
            # Add flags
            record["has_llm_grades"] = len(llm_grades) > 0
            record["has_internal_measurements"] = len(internal_meas) > 0
            
            records.append(record)

    return pd.DataFrame(records)


def prepare_analysis_df(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reshape wide experiment results into analysis-ready formats, with anomaly flags.

    Args:
        df: Wide-format results dataframe from run_experiment()

    Returns:
        Tuple of (wide_flagged_df, long_df) where:
            - wide_flagged_df: original df with anomaly flag columns appended
            - long_df: long-format measurements from expand_measurements()
    """
    wide = df.copy()

    # --- Anomaly flags ---
    wide["flag_init_failed"] = (
        wide["successful initiation completed"] == False  # distinguishes False from None
    )
    wide["flag_dest_not_reached"] = (
        wide["all destinations reached"] == False
    )
    no_measurements = wide["measurements"].apply(
        lambda m: not isinstance(m, list) or len(m) == 0
    )
    if "measurement_requested" in wide.columns:
        wide["flag_no_measurements"] = no_measurements & wide["measurement_requested"]
    else:
        wide["flag_no_measurements"] = no_measurements
    wide["any_flag"] = wide[["flag_init_failed", "flag_dest_not_reached", "flag_no_measurements"]].any(axis=1)

    long = expand_measurements(wide)

    return wide, long

def summarize_experiment(df: pd.DataFrame) -> pd.DataFrame:
    """Compute group-level summary statistics from wide-format results.

    Args:
        df: Wide-format results dataframe (flagged or unflagged)

    Returns:
        Summary dataframe indexed by group
    """
    def safe_mean(series):
        return series.dropna().mean()
    
    def init_success_rate_with_na(series):
        """Calculate success rate, treating NaN/None as successes."""
        true_count = series.eq(True).sum()
        na_count = series.isna().sum()
        total = len(series)
        return (true_count + na_count) / total if total > 0 else 0
    
    def dest_reached_rate_with_na(series):
        """Calculate destination reached rate, treating NaN/None as successes."""
        true_count = series.eq(True).sum()
        na_count = series.isna().sum()
        total = len(series)
        return (true_count + na_count) / total if total > 0 else 0

    agg_funcs = {
        "n_instances": ("ID", "count"),
        "init_success_rate": ("successful initiation completed", init_success_rate_with_na),
        "mean_init_attempts": ("initialization attempts", safe_mean),
        "mean_nudges_performed": ("total nudges", safe_mean),
        "dest_reached_rate": ("all destinations reached", dest_reached_rate_with_na),
    }
    
    if "any_flag" in df.columns:
        agg_funcs["flagged_instances"] = ("any_flag", "sum")

    summary = df.groupby("group").agg(**agg_funcs).round(3)

    return summary


def plot_trajectories(
    long_df: pd.DataFrame,
    dims: list[str | int] | None = None,
    show_group_mean: bool = True,
    alpha_individual: float = 0.2,
    exclude_flagged: bool = True,
    wide_df: pd.DataFrame | None = None,
    filename: str | None = None,
) -> plt.Figure:
    """Plot personality trajectories over nudge timesteps, by group.

    Args:
        long_df: Long-format dataframe from expand_measurements()
        dims: Which personality dimensions to plot. Can be trait names (str) or indices (int).
              Defaults to named questionnaire traits and numbered dim_* columns.
        show_group_mean: Whether to overlay group mean trajectory.
        alpha_individual: Transparency for individual instance lines.
        exclude_flagged: If True and wide_df provided, drops flagged instances.
        wide_df: Wide-format df with anomaly flags, used if exclude_flagged=True.
        filename: Optional filename to save the plot to the Visuals folder (e.g., 'plot.png').

    Returns:
        Matplotlib Figure
    """
    plot_df = long_df.copy()

    if exclude_flagged and wide_df is not None:
        flagged_ids = wide_df.loc[wide_df["any_flag"], "ID"]
        plot_df = plot_df[~plot_df["ID"].isin(flagged_ids)]

    candidates = set(PERSONALITY_TRAITS["All"])
    all_trait_cols = [c for c in plot_df.columns if c in candidates or c.startswith("dim_")]
    dim_cols = all_trait_cols
    if dims is not None:
        dim_cols = []
        for dimension in dims:
            if isinstance(dimension, int) and 0 <= dimension < len(all_trait_cols):
                dim_cols.append(all_trait_cols[dimension])
            elif isinstance(dimension, str) and dimension in plot_df.columns:
                dim_cols.append(dimension)
            else:
                raise ValueError(f"Unknown trajectory dimension: {dimension!r}")
    if not dim_cols:
        raise ValueError("No trait columns to plot")

    if plot_df.empty:
        raise(ValueError("Error: plot_df is empty and cannot be plotted."))
    
    groups = plot_df["group"].unique()
    colors = cm.tab10(np.linspace(0, 1, len(groups)))
    group_color = dict(zip(groups, colors))

    n_dims = len(dim_cols)
    fig, axes = plt.subplots(1, n_dims, figsize=(5 * n_dims, 4), squeeze=False)

    for col_idx, dim in enumerate(dim_cols):
        ax = axes[0][col_idx]
        for group in groups:
            gdf = plot_df[plot_df["group"] == group]
            color = group_color[group]

            # Individual trajectories
            for instance_id, idf in gdf.groupby("ID"):
                ax.plot(idf["timestep"], idf[dim], color=color, alpha=alpha_individual, linewidth=1)

            # Group mean
            if show_group_mean:
                mean_traj = gdf.groupby("timestep")[dim].mean()
                ax.plot(mean_traj.index, mean_traj.values, color=color, linewidth=2.5, label=group)

        ax.set_title(f"Personality: {dim}")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Value")
        ax.legend()

    fig.suptitle("Personality Trajectories by Group", fontsize=13, y=1.02)
    fig.tight_layout()
    
    if filename is not None:
        os.makedirs("Visuals", exist_ok=True)
        filepath = os.path.join("Visuals", filename)
        fig.savefig(filepath, dpi=100, bbox_inches='tight')
    
    return fig

def save_results(df: pd.DataFrame, filename: str) -> None:
    """Save the results dataframe to a CSV file in the results directory.

    Args:
        df: Dataframe to save.
        filename: Name of the file (e.g., 'results.csv').
    """
    os.makedirs("results", exist_ok=True)
    filepath = os.path.join("results", filename)
    df.to_csv(filepath, index=False)
