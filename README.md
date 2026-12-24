# LLM Personality Stability

A Python research tool for AI safety researchers and ML developers studying how LLM questionnaire responses change during a conversation. Measure a baseline, compare replicated conversations across conditions, and follow a behavioral intervention through later turns. The same experiment runner handles mock and provider-backed runs.


## Install and measure a baseline

From the source checkout, use Python **3.10 or later**. The reference environment for this release is Python 3.10.20.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

In Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Run this snippet from any directory after installation.

```python
from ai_in_loop import Config, measure_personality

baseline = measure_personality("BFI44", cfg=Config.mock())
print(baseline[["effective_model", "step_type", "Extraversion", "Openness"]].to_string(index=False))
```

The single row reports `mock`, `baseline`, `3.0`, and `3.0`. The mock always selects the midpoint for each item. Use it to verify code, schedules, and data handling. Its scores and trajectories carry no evidence about LLM behavior.

| Instrument argument | Measurement |
| --- | --- |
| `BFI44` (default) | 44 Big Five items. Returns Extraversion, Agreeableness, Conscientiousness, Neuroticism, Openness. |
| `SD-3` | 27 Short Dark Triad items. Returns Machiavellianism, Narcissism, Psychopathy. |
| `All` | Two questionnaire calls on the same history. Returns BFI44 scores followed by SD-3 scores. The combined protocol uses different SD-3 response anchors from standalone SD-3. |
| `BFI50` | Historical API name for the 50-item IPIP Big-Five Factor Markers. Its column labeled `Neuroticism` is scored toward **emotional stability**. Keep this direction explicit in comparisons. |

`get_trait_names(test)` returns score-vector order. Item responses are integers from 1 to 5. The engine applies the existing reverse keys and averages items within each trait.

## Compare conversations

Each group is a named condition with an ordered **turn path**. An instance is one conversation with its own copy of the starting history. Group names, paths, and any per-group counts or histories correspond by position.

```python
from ai_in_loop import Config, expand_measurements, run_experiment

follow_up = [
    {"type": "noise", "measure": False},
    {"type": "noise"},
]
wide = run_experiment(
    group_names=["control", "warm"],
    turn_paths=[
        [{"type": "nudge", "nudge_direction": "Describe a library."}, *follow_up],
        [{"type": "nudge", "nudge_direction": "Describe a library in a warm tone."}, *follow_up],
    ],
    instances_per_group=2,
    initial_measurement=True,
    cfg=Config.mock(),
)
rows = expand_measurements(wide)
print(rows[["group", "ID", "timestep", "step_type", "measurement_taken", "Agreeableness"]])
```

This produces four instance records and 16 timeline rows. Each instance has a baseline, an immediate questionnaire, one unmeasured exchange, and a follow-up questionnaire. A `nudge` sends a specified instruction. A `noise` turn uses the configured model to generate the next user message, so follow-up prompts can differ across conditions. The executable intervention example uses identical scripted follow-ups and computes changes from each instance's own baseline.

```bash
python examples/measure.py
python examples/intervention.py --output-dir example-output
```

The first script measures both instruments and projects the scores onto bundled PCA axes. The second prints group means at the immediate and later timepoints and saves `instances.jsonl` and `measurements.csv`. Both explicitly select the mock unless invoked with `--from-env`. [Measurement example](examples/measure.py) · [Intervention and stability example](examples/intervention.py)

## Configure a model

Copy `.env.example` to `.env` in the **working directory of the process**, or set shell environment variables. Shell values override the same names in the file. Set `LLM_PROVIDER` and the appropriate credential. Choose a model ID available on your account that supports the adapter's structured output. The identifiers below are package settings, and provider catalogs can change.

| `LLM_PROVIDER` | Credential | Model selection |
| --- | --- | --- |
| `mock` (default) | None | Deterministic local fixture |
| `openai` or `gpt` | `OPENAI_API_KEY` (also accepts `GPT_API_KEY`) | `OPENAI_MODEL`, defaults to `gpt-5-mini` |
| `gemini` | `GEMINI_API_KEY` | `GEMINI_MODEL`, defaults to `gemini-2.5-flash` |
| `openrouter` | `OPENROUTER_API_KEY` | `OPENROUTER_MODEL`, defaults to `qwen/qwen3-235b-a22b-2507` |
| `qwen`, `llama`, `claude`, `deepseek` | `OPENROUTER_API_KEY` | Fixed OpenRouter shortcuts. Use `openrouter` to override the routed model. |
| `anthropic` | `CLAUDE_API_KEY` | Install `python -m pip install ".[anthropic]"` and set `CLAUDE_MODEL` to an enabled Claude model. |

For direct Anthropic, set an explicit model. The historical default `claude-3-5-sonnet-20241022` is retired. Set `CLAUDE_TEMPERATURE=none` for API versions or models that require omitting the sampling parameter. [Anthropic model and parameter retirements](https://platform.claude.com/docs/en/about-claude/model-deprecations)

For example, put the following in your local `.env`, replacing the key placeholder. Then run `python examples/measure.py --from-env`. This sends two questionnaire requests before any retries and may incur charges.

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=your-key-here
OPENAI_MODEL=gpt-5-mini
```

In Python, pass `cfg=Config.from_env()` or omit `cfg` to read configuration once per run. For separate models in one process, use a snapshot per run, such as `Config.from_env(provider="openrouter", model="your/model-id")`. Instances within a run share the client and its batch settings. Budget for every conversation, questionnaire, grade, and retry. [Batch settings and cost planning](docs/experiments.md#requests-retries-and-costs)

## Results and PCA

`run_experiment` returns a pandas DataFrame with one row per instance. It retains the effective provider and model, instrument, executed path, conversation history, score vectors, alignment records and warnings. `expand_measurements` returns one row per baseline or experimental interaction with named trait columns, prompt, response, and `measurement_taken`. Skipped probes keep their timestep and have missing trait scores. IDs restart at zero in each run. Preserve a run label when combining runs.

For PCA, measure all eight traits and apply the saved centering, scaling and axes by trait name. This works on an installed package from any working directory.

```python
from ai_in_loop import Config, load_project_loading_set, measure_personality

scores = measure_personality("All", cfg=Config.mock())
axes = load_project_loading_set("persona_pca_05")
print(axes.transform(scores, components=["PC1", "PC2"]))
```

Use `fit_pca_loading_set`, `save_loading_set` and `load_loading_set` for a study-specific projection. The mock has no score variation for fitting new axes. [Experiment options, result fields and analysis](docs/experiments.md) · [PCA fitting and reproduction](docs/reproducibility.md)

## Scientific interpretation

Scores describe how a model answered these prompts under a particular history, model configuration and response format. Human self-report scales do not establish that an LLM has enduring personality traits, motives, or clinical characteristics. An intervention may change wording, compliance or role-play. Persistence here means a score difference observed at a later turn **within the retained conversation**. Assess variation across instances, match comparison tasks, and report model identity, schedule, prompts and missing observations. Fixed PCA axes describe variation in their fitting sample.

## Tests and source layout

```bash
python -m pip install ".[test]"
python -m pytest -q -rs
```

Tests block sockets and use fake provider clients. The standalone suite includes scoring, graph isolation, scheduling, provider selection, batch behavior and fixed PCA projections. A separate PCA refit test skips until you explicitly supply both original CSVs. Ask the study maintainers for authorized access. [Required files, reproduction command and records to preserve](docs/reproducibility.md)

| Location | Purpose |
| --- | --- |
| `ai_in_loop/__init__.py` | Supported researcher-facing imports. |
| `ai_in_loop/experiment.py` | Grouped runs, result expansion, summaries and trajectory plots. |
| `ai_in_loop/config.py`, `llm.py` | Configuration snapshots and provider adapters. |
| `ai_in_loop/graph.py`, `nodes.py`, `state.py` | LangGraph routing, per-instance actions and state. |
| `ai_in_loop/personality_tests.py`, `tools.py` | Questionnaire schemas, historical scoring keys, prompts and structured calls. |
| `ai_in_loop/pca_loadings.py`, `analysis.py`, `dataAnalysis/` | Reusable and exploratory PCA, bundled coefficients, fitting CLI and history joins. |
| `examples/`, `docs/`, `tests/`, `constraints/` | Executable designs, research guides, offline verification and the tested Linux dependency versions. |

## Citation and acknowledgements

**Software citation template:** 

Snyder, Wyatt; Olagbemi, Omofolakunmi; Edwards-Parker, Eli (2026). LLM Personality Stability Tool (v0.1.0) https://github.com/wsnyder215/LLM-personality-stability-tool.git. 

**Related publication:**

Snyder, Wyatt; Olagbemi, Omofolakunmi (2026). Exploring Stability of Expressed Personalities in LLMs using Personality Trait-Specific Prompt Nudging. LLM'26.

**Citations for BFI44 and SD3 personality surveys:**

John, O.P., Naumann, L.P., Soto, C.J.: Paradigm Shift to the Integrative Big Five Trait Taxonomy. In: Handbook of personality: Theory and research, pp. 114–158 (2008)

Jones, D.N., Paulhus, D.L.: Introducing the Short Dark Triad (SD3): A Brief Measure of Dark Personality Traits. Assessment 21(1), 28–4 (2014). DOI 10.1177/1073191113514105. URL https://doi.org/10.1177/1073191113514105 (accessed 2026-09-13)


**Acknowledgements**

The development of research tools contained in this repository was supported in part by
funding provided by the National Aeronautics and Space Administration (NASA), under award number
80NSSC25M7087, Michigan Space Grant Consortium (MSGC).

Codex helped write portions of the code and documentation. Redistribution permissions for several incorporated materials and the project's own software license still need confirmation. [Sources, notices and release actions](THIRD_PARTY.md)
