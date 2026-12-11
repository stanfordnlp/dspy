**To read the documentation, visit [dspy.ai](https://dspy.ai).**

# Modifying the DSPy documentation

The site builds with [Zensical](https://zensical.org/) through `docs/scripts/build_docs.py` (see `.github/workflows/docs-push.yml`).

## Build locally

From the repository root, install the docs dependencies and DSPy in editable mode, then run the build script:

```bash
pip install -r docs/requirements.txt -e .
python docs/scripts/build_docs.py current --config docs/mkdocs.yml --output docs/site
```

Preview the built site locally with:

```bash
python -m http.server --directory docs/site
```

If you add or rename public Python APIs, regenerate the API reference stubs from `docs/` before building:

```bash
cd docs
python scripts/generate_api_docs.py
python scripts/generate_api_summary.py
```

## CI and deployment

Pull requests that touch `docs/`, `dspy/`, `pyproject.toml`, or `uv.lock` run `python docs/scripts/build_docs.py current --config docs/mkdocs.yml --output docs/site`. Pushes to `main` build and publish `current` to `dspy.ai`.

## `llms.txt`

The build generates `/llms.txt` and a Markdown copy of each page at `<route>/index.md`. Configure its description and sections in `docs/build.yml` under `llms`; the generator lives in `docs/scripts/zensical_build.py`.
