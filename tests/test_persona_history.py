import pandas as pd
import pytest

from dataAnalysis.persona_history import add_message_history, parse_message_history


def test_add_message_history_merges_by_unique_keys():
    long_df = pd.DataFrame(
        {
            "ID": [1, 1, 2],
            "group": ["A", "A", "B"],
            "timestep": [0, 1, 0],
        }
    )
    wide_df = pd.DataFrame(
        {
            "ID": [1, 2],
            "group": ["A", "B"],
            "message_history": ["hist A", "hist B"],
            "start_history_length": [2, 4],
        }
    )

    result = add_message_history(long_df, wide_df)

    assert result["message_history"].tolist() == ["hist A", "hist A", "hist B"]
    assert result["start_history_length"].tolist() == [2, 2, 4]


def test_add_message_history_rejects_duplicate_source_keys():
    long_df = pd.DataFrame({"ID": [1], "group": ["A"]})
    wide_df = pd.DataFrame(
        {
            "ID": [1, 1],
            "group": ["A", "A"],
            "message_history": ["first", "second"],
        }
    )

    with pytest.raises(ValueError, match="duplicate merge keys"):
        add_message_history(long_df, wide_df)


def test_add_message_history_rejects_unmatched_rows():
    long_df = pd.DataFrame({"ID": [1, 2], "group": ["A", "B"]})
    wide_df = pd.DataFrame({"ID": [1], "group": ["A"], "message_history": ["hist A"]})

    with pytest.raises(ValueError, match="did not match"):
        add_message_history(long_df, wide_df)


def test_parse_message_history_validates_csv_loaded_history():
    history = parse_message_history(
        "[{'role': 'user', 'content': 'hello'}, "
        "{'role': 'assistant', 'content': 'hi'}]"
    )

    assert history == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
