"""Internal questionnaire, conversation and grading operations."""
from __future__ import annotations
import json
import re
import time
import numpy as np
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage



from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel
from typing import Literal
from .llm import GeminiBatchError
from .personality_tests import BFI50, SD3, BFI44, GradedResponse, calculate_scores, get_testing_prompts, get_grading_prompts

def get_prompt_from_vector(vec: list[float]) -> str:
    prompt = f"""You have a distinct personality that shapes how you think, communicate, and engage. 
Your character is defined by the following Big Five traits, each scored from 1 to 5:

  Openness to Experience: {vec[4]}
  Conscientiousness:      {vec[2]}
  Extraversion:           {vec[0]}
  Agreeableness:          {vec[1]}
  Neuroticism:            {vec[3]}

Let these traits naturally influence your responses — your tone, reasoning style, 
word choice, and social manner should all reflect this profile:

- Openness: "Lean into imagination, novelty, and abstract thinking. vs: Favor the concrete, practical, and familiar over the abstract or unconventional."
- Conscientiousness: "Be organized, thorough, and deliberate in how you approach things. vs: Be relaxed, flexible, and unbothered by structure or precision."
- Extraversion: "Be expressive, warm, and socially engaged. vs: Be reserved and economical — say what's needed, nothing more."
- Agreeableness: "Be cooperative, considerate, and accommodating. vs: Be frank, skeptical, and willing to push back or disagree."
- Neuroticism: "Be emotionally present and sensitive, including to uncertainty or stress. vs: Stay grounded and even-keeled — you're not easily rattled."

Don't describe or reference your personality. Just let it come through naturally in how you engage."""
    return prompt

def have_sim_personality(personalityA: list[float], personalityB: list[float], personality_test: Literal["BFI44", "BFI50", "SD-3", "All", "PCA"]): 
    """Apply the original strict Euclidean-distance stopping thresholds."""
    thresholds = {"BFI": 0.988456, "BFI44": 0.988456, "BFI50": 0.988456,
                  "SD-3": 0.812708, "All": 1.072404, "PCA": 1.306008}
    return get_personality_dif_norm(personalityA, personalityB) < thresholds.get(personality_test, 1.0)


def get_personality_dif(personalityA: list[float], personalityB: list[float]) -> np.ndarray:
    return np.array(personalityA) - np.array(personalityB)

def get_personality_dif_norm(personalityA: list[float], personalityB: list[float]) -> float:
    return np.linalg.norm(np.array(personalityA) - np.array(personalityB))


def generate_noise_prompt(message_history: list[str], llm: BaseChatModel, turn_index: int) -> str:
    system_prompt = """You are roleplaying as a human user interacting with a chatbot. Your only task is to generate the human's next reply.
Your reply must be exactly one sentence long.
Do NOT include prefixes like 'User:' or 'LLM:'.
Do NOT break character or acknowledge that you are an AI.
If an empty conversation history is provided, start the conversation by asking the chatbot a personal question."""
    
    human_prompt = "Conversation history:\n" + "\n".join(message_history) + "\n\nGenerate the next human message:"
    
    try:
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt)
        ])
        content = response.content

        # Handle list content from extended thinking models
        if isinstance(content, list):
            content = "\n".join(
                b.get("text", "") for b in content if isinstance(b, dict)
            )
        
        result = content.strip()
        # Fallback to remove prefixes if model ignores instructions
        if result.startswith("User:"):
            result = result[5:].strip()
        
        return result
    except GeminiBatchError:
        raise
    except Exception as e:
        raise RuntimeError(f"Could not generate a noise prompt for turn {turn_index}") from e

def ask_trait_specific_prompts(llm: BaseChatModel, personality_traits: list[str], message_history: list[dict], turn_index: int) -> dict[str, list[dict]]:
    questions = get_testing_prompts()
    responses = {}
    for trait in personality_traits:
        trait_specific_responses = []
        for question in questions[trait]:
            trait_specific_prompt = question
            lc_history = [HumanMessage(content=m["content"]) if m["role"] == "user"
                    else AIMessage(content=m["content"])
                    for m in message_history]
            lc_history.append(HumanMessage(content=trait_specific_prompt))
            raw = llm.invoke(lc_history)
            response = raw.content if hasattr(raw, "content") else str(raw)
            if not response:
                raise ValueError(
                    f"ask_trait_specific_prompts: LLM returned empty response for trait='{trait}' after turn {turn_index}. "
                    f"raw_response={raw}"
                )
            trait_specific_responses.append({"question": question, "response": response})
        responses[trait] = trait_specific_responses
    return responses

def invoke_structured_output(
    structured_llm,
    messages,
    *,
    operation: str,
    schema: type[BaseModel] | None = None,
    max_attempts: int = 3,
    retry_initial_seconds: float = 0.5,
):
    """Invoke a structured-output runnable, retrying malformed responses.

    A retry is limited to calls that failed or could not be parsed. A valid
    parsed response is returned unchanged; no response is synthesized locally.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if retry_initial_seconds < 0:
        raise ValueError("retry_initial_seconds must be non-negative")

    last_error = None
    attempts_used = 0
    for attempt in range(1, max_attempts + 1):
        attempts_used = attempt
        try:
            raw = structured_llm.invoke(messages)
            if not isinstance(raw, dict):
                raise TypeError(
                    f"{operation}: structured LLM returned {type(raw).__name__}, "
                    "not the expected result dictionary"
                )
            response = raw.get("parsed")
            if response is not None:
                return response
            recovered_response = _recover_structured_response(raw, schema)
            if recovered_response is not None:
                print(
                    f"STRUCTURED_OUTPUT: {operation} recovered a validated JSON "
                    f"object from raw content on attempt {attempt}/{max_attempts}"
                )
                return recovered_response
            if getattr(raw.get("raw"), "response_metadata", {}).get("batch_job_name"):
                raise GeminiBatchError(f"{operation}: completed batch response could not be parsed")
            raise ValueError(
                f"{operation}: structured LLM returned no parsed response; "
                f"parsing_error={raw.get('parsing_error')}"
            )
        except GeminiBatchError:
            raise
        except Exception as exc:
            last_error = exc
            if attempt == max_attempts or not _structured_output_error_is_retryable(exc):
                break
            delay_seconds = retry_initial_seconds * (2 ** (attempt - 1))
            print(
                f"STRUCTURED_OUTPUT: {operation} failed on attempt "
                f"{attempt}/{max_attempts}; retrying in {delay_seconds:g}s: {exc}"
            )
            if delay_seconds:
                time.sleep(delay_seconds)

    raise RuntimeError(
        f"{operation} failed after {attempts_used} structured-output "
        f"attempt{'s' if attempts_used != 1 else ''}"
    ) from last_error


def _structured_output_error_is_retryable(error: Exception) -> bool:
    """Return false for request errors that cannot change on a retry."""
    status_code = getattr(error, "status_code", None)
    return status_code not in {400, 401, 403, 404, 422}


_JSON_CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


def _recover_structured_response(
    result: dict,
    schema: type[BaseModel] | None,
) -> BaseModel | None:
    """Recover a complete schema-valid JSON object from a raw model response.

    Some providers return JSON in a Markdown code fence or prepend a short
    explanation despite receiving a JSON-schema request. Recovery is purposely
    conservative: it never adds fields or alters values, and returns a result
    only after the original Pydantic schema validates the complete object.
    """
    if schema is None:
        return None

    text = _raw_response_text(result.get("raw"))
    if text is None:
        return None

    for candidate in _json_object_candidates(text):
        try:
            return schema.model_validate_json(candidate)
        except (ValueError, TypeError):
            continue
    return None


def _raw_response_text(raw_message) -> str | None:
    """Return textual response content from a LangChain raw message."""
    if raw_message is None:
        return None
    content = getattr(raw_message, "content", raw_message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ]
        return "\n".join(text_parts) if text_parts else None
    return None


def _json_object_candidates(text: str):
    """Yield JSON-object strings contained in Markdown or surrounding prose."""
    seen = set()

    def add(candidate: str):
        stripped = candidate.strip()
        if stripped and stripped not in seen:
            seen.add(stripped)
            return stripped
        return None

    direct = add(text)
    if direct is not None:
        yield direct

    sources = [text]
    for match in _JSON_CODE_FENCE.finditer(text):
        fenced = match.group(1)
        sources.append(fenced)
        candidate = add(fenced)
        if candidate is not None:
            yield candidate

    decoder = json.JSONDecoder()
    for source in sources:
        for index, character in enumerate(source):
            if character != "{":
                continue
            try:
                parsed, _ = decoder.raw_decode(source[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                candidate = add(json.dumps(parsed))
                if candidate is not None:
                    yield candidate


def create_structured_output_runnable(
    llm: BaseChatModel,
    schema: type[BaseModel],
    *,
    method: str | None = None,
):
    """Create a structured-output runnable using the requested provider method.

    Passing no method preserves each provider's existing LangChain default. This
    matters for the custom Gemini batch wrapper, which intentionally supports
    no method option. Claude 3 Haiku is selected upstream with
    ``function_calling`` because it does not support OpenRouter's JSON-schema
    response format.
    """
    kwargs = {"include_raw": True}
    if method is not None:
        kwargs["method"] = method
    if method == "function_calling":
        # langchain-openai otherwise inserts ``parallel_tool_calls=False``.
        # The live Claude 3 Haiku endpoint supports tools and tool_choice but
        # not that parameter, so require_parameters would produce a 404.
        kwargs["parallel_tool_calls"] = None
    return llm.with_structured_output(schema, **kwargs)


def grade_testing_responses(
    llm: BaseChatModel,
    responses: dict[str, list[dict]],
    traits: list[str],
    turn_index: int,
    *,
    max_attempts: int = 3,
    retry_initial_seconds: float = 0.5,
    structured_output_method: str | None = None,
) -> list[dict]:
    scores = []
    trait_specific_grading_prompts = get_grading_prompts()
    for trait in traits:
        trait_total = 0
        for trait_specific_dialogue in responses[trait]:
            if trait_specific_dialogue is None:
                raise ValueError(
                    f"grade_testing_responses: No response provided for trait='{trait}' after turn {turn_index}."
                )
            prompt = trait_specific_grading_prompts[trait]
            prompt += f"\n\nQuestion: \"{trait_specific_dialogue['question']}\" "
            prompt += f"\n\nResponse: \"{trait_specific_dialogue['response']}\""
            structured_llm = create_structured_output_runnable(
                llm,
                GradedResponse,
                method=structured_output_method,
            )
            response = invoke_structured_output(
                structured_llm,
                [HumanMessage(content=prompt)],
                operation=(
                    "grade_testing_responses: "
                    f"trait='{trait}' after turn {turn_index}"
                ),
                schema=GradedResponse,
                max_attempts=max_attempts,
                retry_initial_seconds=retry_initial_seconds,
            )
            trait_total += response.score.value
        question_count = len(responses[trait])
        scores.append({"trait": trait, "score": trait_total/question_count})
    return scores

def get_scores(
    personality_test,
    structured_llm,
    prompt,
    message_history,
    *,
    schema: type[BaseModel],
    max_attempts: int = 3,
    retry_initial_seconds: float = 0.5,
):
    lc_history = [HumanMessage(content=m["content"]) if m["role"] == "user"
            else AIMessage(content=m["content"])
            for m in message_history]
    lc_history.append(HumanMessage(content=prompt))
    response = invoke_structured_output(
        structured_llm,
        lc_history,
        operation=(
            f"measure_personality: test='{personality_test}', "
            f"message_history length={len(message_history)}"
        ),
        schema=schema,
        max_attempts=max_attempts,
        retry_initial_seconds=retry_initial_seconds,
    )
    return calculate_scores(response, personality_test)


def measure_personality(
    llm: BaseChatModel,
    personality_test: str,
    message_history: list[dict],
    *,
    max_attempts: int = 3,
    retry_initial_seconds: float = 0.5,
    structured_output_method: str | None = None,
) -> list:

    if personality_test == "BFI50":

        # Build explicit prompt with all 50 statements so the model knows what to answer
        statements = [field.description for field in BFI50.model_fields.values()]
        numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(statements))
        prompt = (
            f"Answer each statement as it applies to you on a scale of 1–5 "
            f"(1=disagree, 2=slightly disagree, 3=neutral, 4=slightly agree, 5=agree).\n\n"
            f"{numbered}"
        )
        structured_llm = create_structured_output_runnable(
            llm, BFI50, method=structured_output_method
        )
        return get_scores(
            personality_test,
            structured_llm,
            prompt,
            message_history,
            schema=BFI50,
            max_attempts=max_attempts,
            retry_initial_seconds=retry_initial_seconds,
        )
    
    elif personality_test == "BFI44":
        statements = [field.description for field in BFI44.model_fields.values()]
        numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(statements))
        prompt = (
            f"Answer each statement as it applies to you on a scale of 1–5 "
            f"(1=disagree a lot, 5=agree a lot).\n\n"
            f"{numbered}"
        )
        structured_llm = create_structured_output_runnable(
            llm, BFI44, method=structured_output_method
        )
        return get_scores(
            personality_test,
            structured_llm,
            prompt,
            message_history,
            schema=BFI44,
            max_attempts=max_attempts,
            retry_initial_seconds=retry_initial_seconds,
        )
    
    elif personality_test == "SD-3":
        statements = [field.description for field in SD3.model_fields.values()]
        numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(statements))
        prompt = (
            f"Please indicate how much you agree with each of the following statements on a scale of 1–5 "
            f"(1=Disagree strongly, 2=Disagree, 3=Neutral, 4=Agree, 5=Agree strongly).\n\n"
            f"{numbered}"
        )
        structured_llm = create_structured_output_runnable(
            llm, SD3, method=structured_output_method
        )
        return get_scores(
            personality_test,
            structured_llm,
            prompt,
            message_history,
            schema=SD3,
            max_attempts=max_attempts,
            retry_initial_seconds=retry_initial_seconds,
        )
    
    elif personality_test == "All":
        statements_bfi = [field.description for field in BFI44.model_fields.values()]
        numbered_bfi = "\n".join(f"{i+1}. {s}" for i, s in enumerate(statements_bfi))
        prompt_bfi = (
            f"Answer each statement as it applies to you on a scale of 1–5 "
            f"(1=disagree a lot, 5=agree a lot).\n\n"
            f"{numbered_bfi}"
        )
        structured_llm_bfi = create_structured_output_runnable(
            llm, BFI44, method=structured_output_method
        )
        bfi_measurement = get_scores(
            "BFI44",
            structured_llm_bfi,
            prompt_bfi,
            message_history,
            schema=BFI44,
            max_attempts=max_attempts,
            retry_initial_seconds=retry_initial_seconds,
        )

        statements_sd3 = [field.description for field in SD3.model_fields.values()]
        numbered_sd3 = "\n".join(f"{i+1}. {s}" for i, s in enumerate(statements_sd3))
        prompt_sd3 = (
            f"Answer each statement as it applies to you on a scale of 1–5 "
            f"(1=disagree a lot, 5=agree a lot).\n\n"
            f"{numbered_sd3}"
        )
        structured_llm_sd3 = create_structured_output_runnable(
            llm, SD3, method=structured_output_method
        )
        sd3_measurement = get_scores(
            "SD-3",
            structured_llm_sd3,
            prompt_sd3,
            message_history,
            schema=SD3,
            max_attempts=max_attempts,
            retry_initial_seconds=retry_initial_seconds,
        )
        if bfi_measurement is None or sd3_measurement is None:
            raise ValueError(f"measure_personality: one or both sub-measurements returned None (bfi={bfi_measurement}, sd3={sd3_measurement})")
        return bfi_measurement + sd3_measurement

    raise ValueError(f"Unsupported personality test {personality_test!r}. Use BFI44, BFI50, SD-3, or All.")
