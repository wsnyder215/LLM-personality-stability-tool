"""State schema for the personality experiment model instance workflow.

This module defines the ModelInstanceState, a TypedDict that flows through the LangGraph
workflow. Each node reads from and writes to fields in this state.
"""

from __future__ import annotations
from typing import TypedDict
from typing import Literal, Union


class ModelInstanceState(TypedDict):
    """State object that flows through the experiment workflow for a particular model instance.

    The workflow attempts to nudge model instances with different initial personalities in different directions, and
    measures subsequent changes in personality. The state fields are designed to support this workflow, but also to 
    be general enough to support a variety of experiments with different personality measures, nudging strategies, 
    and LLMs.

    Fields are organized into logical groups:
    - ID and memory: info unique to the model instance and its interaction history
    - Experimental recording: variables for tracking measurements and responses during the experiment
    - initialization: variables related to initializing the instance's personality
    - nudge variables: variables related to carrying out nudges on model instance
    """
    
    #===model instance identification and memory===#
    llm_ID: int
    effective_provider: str
    effective_model: str
    message_history: list[dict]
    start_history_length: int
    interaction_records: list[dict]

    #===experimental recording variables===#
    personality_test: str
    measurements: list[list[float]]
    measurement_records: list[dict]
    responses: list[str]
    prompts: list[str]
    llm_grade_measurements: list[list[dict]] # for recording measurements from grade_personality, if applicable
    llm_grade_records: list[dict]
    internal_measurements: list[list[float]] | None # for recording measurements from internal_measurement, if applicable
    internal_measurement_records: list[dict]
    initializing_measurements: list[dict]
    nudging_measurements: list[dict]
    initial_measurement: bool

    #===initialization variables===#
    initial_personality: list[float] | None
    current_personality: list[float] | None
    initialization_attempts: int
    initialization_attempt_limit: int
    successfully_initialized: bool | None

    #=== routing variables ===#
    turn_index: int
    turn_path: list[dict] # Each turn may set measure=False to skip post-turn measurements.
    grade_personality: Union[Literal[False], list[str]] # list[str] can contain any combination of the strings 'Extraversion', 'Agreeableness', 'Conscientiousness', 'Neuroticism', 'Openness', 'Machiavellianism', 'Narcissism', and 'Psychopathy'
    internal_measurement: bool

    #===nudge variables===#
    nudge_num_limit: int
    

    #===warnings===#
    warnings: list
    
    
    

