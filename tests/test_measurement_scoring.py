import pytest

from ai_in_loop.personality_tests import BFI44, SD3, calculate_scores
from ai_in_loop.tools import measure_personality


# Signed question numbers freeze the historical reverse keys and trait order.
@pytest.mark.parametrize(("schema", "name", "keys"), [
    (BFI44, "BFI44", [
        [1, -6, 11, 16, -21, 26, -31, 36],
        [-2, 7, -12, 17, 22, -27, 32, -37, 42],
        [3, -8, 13, -18, -23, 28, 33, 38, -43],
        [4, -9, 14, 19, -24, 29, -34, 39],
        [5, 10, 15, 20, 25, 30, -35, 40, -41, 44],
    ]),
    (SD3, "SD-3", [
        [1, 2, 3, 4, 5, 6, 7, 8, 9],
        [10, -11, 12, 13, 14, -15, 16, -17, 18],
        [19, -20, 21, 22, 23, 24, -25, 26, 27],
    ]),
])
def test_every_item_keeps_its_original_weight_and_direction(schema, name, keys):
    neutral = dict.fromkeys(schema.model_fields, 3)
    for question in range(1, len(neutral) + 1):
        answers = {**neutral, f"q{question}": 5}
        expected = [3 + 2 * (int(question in key) - int(-question in key)) / len(key)
                    for key in keys]
        assert calculate_scores(schema(**answers), name) == pytest.approx(expected)


def test_combined_measurement_keeps_bfi_then_sd3_and_historical_prompts():
    class FixedModel:
        def with_structured_output(self, schema, **kwargs):
            class Questionnaire:
                def invoke(self, messages):
                    prompts.append((schema, messages[-1].content))
                    return {"parsed": schema(**dict.fromkeys(schema.model_fields, 5))}
            return Questionnaire()

    prompts = []
    model = FixedModel()
    bfi = measure_personality(model, "BFI44", [])
    sd3 = measure_personality(model, "SD-3", [])
    combined = measure_personality(model, "All", [])
    assert combined == bfi + sd3
    assert [schema for schema, _ in prompts] == [BFI44, SD3, BFI44, SD3]
    assert prompts[0] == prompts[2]
    assert prompts[1][1].split("\n\n")[1] == prompts[3][1].split("\n\n")[1]
    assert "Disagree strongly" in prompts[1][1]
    assert "disagree a lot" in prompts[3][1]


def test_legacy_bfi50_fourth_score_increases_with_emotional_stability():
    from ai_in_loop.personality_tests import BFI50

    answers = dict.fromkeys(BFI50.model_fields, 3)
    answers.update(q4=1, q9=5)  # less easily stressed, more relaxed
    assert calculate_scores(BFI50(**answers), "BFI50")[3] == pytest.approx(3.4)
