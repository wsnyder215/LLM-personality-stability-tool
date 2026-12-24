"""Keep test discovery and execution independent of researchers' provider settings."""

import os
from pathlib import Path

import pytest
import pytest_socket


def pytest_addoption(parser):
    parser.addoption(
        "--pca-source-dir",
        type=lambda path: Path(path).resolve(),
        help="Directory containing both original PCAStats input CSVs for the reproduction test.",
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_collection(session):
    # --disable-socket covers test execution. Block connections during imports too.
    pytest_socket.disable_socket()
    try:
        yield
    finally:
        pytest_socket.enable_socket()


@pytest.fixture(autouse=True)
def isolated_configuration(monkeypatch, tmp_path):
    # Each test gets its own working directory (and hence its own optional .env).
    monkeypatch.chdir(tmp_path)
    for key in tuple(os.environ):
        if key.startswith(("GEMINI_", "OPENAI_", "GPT_", "CLAUDE_", "OPENROUTER_",
                           "ANTHROPIC_", "STRUCTURED_OUTPUT_", "LANGCHAIN_", "LANGSMITH_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("LLM_PROVIDER", "mock")
