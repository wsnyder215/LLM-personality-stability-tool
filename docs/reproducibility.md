# Reproducing a run or projection

Record the package revision or release artifact hash, Python version and installed dependency versions (e.g. `python -m pip freeze`). Keep the experiment script, exact starting histories, groups, counts, instrument, per-turn prompts and measurement flags, destination thresholds/limits, and the wide result records. Include model ID, run date, temperature, reasoning settings, batch mode, retry settings and worker count. Store only the non-secret configuration values needed for replication. An environment file or serialized config can contain credentials.

The data record identifies the selected provider and model. A shortcut such as `qwen` is recorded as `openrouter` and the routed model ID. Provider-managed aliases, changing endpoints, and sampling limit exact replay. For model comparisons attach a unique run ID to both wide and long tables and group by run as well as instance. Report failed initialization, warnings, skipped probes and the number of observations contributing to each estimate.

## Repeat the release environment

The optional constraints file records the resolved runtime, test and direct Anthropic dependencies from the offline release check on Linux x86-64 and CPython 3.10.20. In a fresh environment on that platform, install from the checkout:

```bash
python -m pip install -c constraints/py310-linux.txt ".[test,anthropic]"
```

The normal installation uses the compatible ranges in `pyproject.toml`. For exact archival replay, preserve the distribution and dependency wheels and their checksums alongside the run.

## Reuse or fit PCA axes

The installed `persona_pca_05` resource stores the order of eight raw traits, fitted means, population-standard-deviation scales, five loading vectors and their explained-variance ratios. Its metadata identifies 196 observations and a requested variance fraction of 0.95. `load_project_loading_set()` loads it without any source CSVs. `axes.transform(frame)` matches columns by name, applies the saved scaling and returns a DataFrame indexed like the input. Use complete measured rows, or pass `allow_missing=True` to preserve gaps as missing coordinates. Apply identical axes to comparable instruments across runs. Their orientation and interpretation depend on the original fitting data.

For new axes, fit on the intended reference sample, save the complete loading set and reuse it for comparisons. A combined CSV must contain the eight named traits with finite values, variation in each trait and at least two complete observations.

```bash
python -m dataAnalysis.generate_pca_loadings measurements.csv follow_up.json --name follow_up
```

For paired tables, pass the primary file first and `--supplemental-data second.csv`. Use unique matching `ID` and `timestep` in both files. The utility checks key uniqueness and missing supplemental scores. Record the observation selection and source checksums. Load a user-created file with `load_loading_set("follow_up.json")`; registered package resources are reserved for distributed loading sets. In Python, `fit_pca_loading_set(frame, trait_columns=..., name=..., n_components=...)` can fit a different trait subset.

## Verification with and without original data

From a checkout with the test extra installed, run `python -m pytest -q -rs`. Sockets are disabled during collection and test execution. Providers are mocked, provider settings are isolated per test, and the shipped axes are checked against fixed projections of synthetic scores. To run just the standalone suite, use `python -m pytest -q --ignore=tests/reproduction`.

The original experimental rows and transcripts are unavailable in this release. Contact the study maintainers with the dataset filenames, intended use and requested version. A public access endpoint, access terms and checksums for the original files have yet to be supplied. If authorized, place both files in a directory of your choosing:

- `05personaInit_pca_results.csv` with the Big Five columns
- `05personaInit_pca_results_sd3.csv` with the Short Dark Triad columns

```bash
python -m pytest -q tests/reproduction --pca-source-dir=/path/to/authorized/files
```

The refit reads only the supplied directory. Without that option it skips. With the option, a missing file fails the test. It compares the fitted loadings and projected observations against the shipped definition. This is a refit of the saved axes. Reproducing the original provider interactions additionally requires the original protocols, model access and histories.
