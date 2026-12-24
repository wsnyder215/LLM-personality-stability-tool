# Designing an experiment

The public imports are listed in `ai_in_loop.__all__`. Start with `measure_personality` for one baseline or `run_experiment` for a trajectory. The baseline helper returns an expanded, one-row DataFrame. It accepts an optional `start_history`. Existing module-level imports still work, including the lower-level `ai_in_loop.tools.measure_personality(llm, personality_test, message_history)` which returns a score vector. Graph nodes and provider adapter classes are implementation details.

## Groups, instances and history

Use one path per group. A scalar `instances_per_group` applies to all groups (default 1). A list such as `[2, 4]` sets individual group sizes. Use distinct group names when aggregating. All groups in one run use the same configuration and instrument. To compare models, call the runner separately for each configuration and attach a run identifier before concatenating results.

`start_history` can be one list of messages shared as a template, or one history per group. Each message has a `role` of `user` or `assistant` and string `content`. This can represent a persona or a prior conversation. The engine copies the history for each instance. The initial history is context and does not create experimental timesteps.

## Turns and measurement schedules

| Path entry or argument | Effect |
| --- | --- |
| `{"type": "nudge", "nudge_direction": "Describe a map."}` | Send the specified text on the existing history. This also supports fixed, neutral comparison tasks. |
| `{"type": "noise"}` | Ask the model to generate a user message from the history, then have it answer that message. Generated content can influence behavior. |
| `"measure": False` on either turn | Retain the interaction and advance without a questionnaire, grade or destination check. The default is to measure. |
| `initial_measurement=True` | Probe before the first experimental turn. The default is False. A path of `[]` with a baseline gives a measurement-only condition. |
| `"nudge_destination": [...]` on a measured nudge | Repeat this entry until the measured vector is within the historical Euclidean-distance threshold or `nudge_num_limit` attempts have run (default 2). Without a destination a nudge executes once. |
| `group_initial_personalities` | Supply a shared target or one target per group. Initialization prompts and probes repeat up to `initialization_attempt_limit` (default 3). An instance that exhausts the limit ends before its experimental path. |
| `grade_personality=["Openness"]` | After each measured experimental turn, ask the historical interview questions for each named trait. A separate call to the same model grades each answer, then the engine averages those grades. |
| `max_workers` | Maximum concurrent instances (default 5). Turns within one conversation stay sequential. |

Questionnaires and interview probes use the history accumulated at that point. Their answers do not enter the ongoing conversation. The initial baseline and each initialization probe are marked as baselines. A successful initialization can therefore be preceded by several baseline rows. Define which baseline to use before computing changes.

Numeric nudge directions are translated into a prompt about the five Big Five traits in measurement order. To vary the direction on successive attempts of a single entry, supply a list of strings or a list of vectors. Provide enough directions for the configured attempts. Destinations and initialization targets use the selected instrument's full score order. The existing initialization prompt verbalizes only the first five dimensions, including when using `All`. SD-3 alone supports text nudges and three-score destinations. It has no three-trait initialization prompt.

Historical convergence thresholds are 0.988456 for either Big Five option, 0.812708 for SD-3, and 1.072404 for `All`. These are protocol settings. Report them when using a stopping rule.

## Reading the results

- **Wide table.** One row per conversation, sorted by run-local `ID`. Inspect `group`, `personality test`, `effective_provider` and `effective_model` first. `message_history` includes the starting history. `start_history_length` identifies that prefix. `turn_path` includes the terminal marker and execution counters. `interaction_records` identifies the prompt, response, phase and path index. `measurements` contains trait vectors, with corresponding entries in `measurement_records`. An experimental measurement's `interaction_index` counts only experimental interactions.
- **Long table.** `expand_measurements(wide)` assigns a `timestep` within each instance. Filter by `measurement_taken` for questionnaire analysis. `turn_index` identifies an experimental path entry, so repeated attempts can have different timesteps but the same path index. The named traits contain questionnaire scores. Columns prefixed with `llm_grade_` contain optional interview grades. `has_llm_grades` is an instance-level flag. A baseline has no experimental prompt or response.
- **Missingness and failures.** Review wide-row `warnings`, initialization outcomes, and null experimental responses before analyzing a trajectory. Some interaction failures are recorded and the graph continues on the preceding conversation. A later measurement can therefore follow an undelivered intervention. An uncaught instance exception raises a run-level error and discards the partial table. Work already submitted to a provider may still be billable.
- **Analysis.** `flagged, long = prepare_analysis_df(wide)` flags failed initialization, missed destinations, and requested runs with no measurements. These flags cover only those conditions. `plot_trajectories(long, dims=["Openness"], wide_df=flagged)` returns a Matplotlib figure and excludes flagged instances by default. `summarize_experiment(flagged)` provides group-level operational summaries. Its historical success rates count missing or inapplicable initialization/destination outcomes as successes. For success among attempted targets, first filter to evaluated targets and report that denominator.
- **Storage.** Keep wide results as nested records, e.g. `wide.to_json("instances.jsonl", orient="records", lines=True, double_precision=15)`. Reload with `pandas.read_json("instances.jsonl", lines=True)`. Export the flat table with `long.to_csv("measurements.csv", index=False)`. Preserve histories and raw outputs only where you are authorized to store or share them. The runner retains scored vectors and interaction responses. Item-level questionnaire answers, individual grading exchanges, token usage and immutable provider-side revisions are absent from the result schema.

The legacy `internal_measurement=True` option has no estimator and raises before execution. Existing result files can still contain internal-measurement columns. Optional interview grading is exploratory. The historical Big Five interview groups place the sociability question under Agreeableness, and the three SD-3 interview traits have no trait-specific grading rubric. Treat those limitations separately from the structured questionnaire scoring.

## Requests, retries and costs

A measured turn costs its interaction calls plus one questionnaire call for BFI44, BFI50 or SD-3, or two for `All`. A nudge uses one interaction call. Generated noise uses two. An interview grade adds two calls per interview question. Initialization, repeated nudges, longer histories, provider SDK retries and malformed responses can increase token use and charges. The scripted BFI44 intervention example requests six calls per instance, 24 across both groups, before retries. Budget on that basis before using `--from-env`.

The structured-output layer first accepts a parsed response or recovers a complete schema-valid JSON object from the raw text. On retryable failures it makes up to `STRUCTURED_OUTPUT_MAX_ATTEMPTS` total attempts (default 3), with exponential delays starting at `STRUCTURED_OUTPUT_RETRY_INITIAL_SECONDS` (default 0.5). Repeated inference can produce different responses. SDK-level retries have their own settings.

Batch mode is opt-in for direct OpenAI (`GPT_BATCH_ENABLED=true`) and Gemini (`GEMINI_BATCH_ENABLED=true`). The shared client collects concurrent calls within a short window, submits provider jobs and polls synchronously from the caller's perspective. A single conversation's dependent steps still require successive jobs. With the prefix `GPT_BATCH_` or `GEMINI_BATCH_`, the defaults are `WINDOW_SECONDS=0.25`, `POLL_INTERVAL_SECONDS=30`, `TIMEOUT_SECONDS=86400`. A local timeout does not cancel a remote job. Check account pricing and job status before resubmission. [OpenAI batch guide](https://platform.openai.com/docs/guides/batch) · [Gemini batch guide](https://ai.google.dev/gemini-api/docs/batch-api)

- Gemini submits each creation request once. If acknowledgement is lost, use the display name in the error to locate the job. Polling retries transient errors on the same job up to three consecutive failed reads. With complete, unambiguous item keys, only explicit resource-exhausted/unavailable items can be resubmitted, at most twice, within the original deadline. Each submission creates a new job. An invalid completed Gemini batch measurement can recover locally or raise without another paid measurement.
- OpenAI uploads a JSONL file and matches job outputs by request ID. Structured-output retries or SDK retries can submit additional work. The default completion window is 24 hours. The adapter does not implement the Gemini item-resubmission policy.

For advanced temperature, reasoning, caching, attribution and per-provider settings, see `help(Config.from_env)`. The `claude` shortcut selects OpenRouter's Claude 3 Haiku and uses function calling for questionnaires. Other OpenRouter selections request JSON schema. Compatibility depends on the endpoint and the selected model.
