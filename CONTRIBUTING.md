# Contributing

## Local setup

Use Python 3.12 or newer on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

## Quality gates

Run these before opening a pull request:

```powershell
python -m ruff check app scripts tests
python -m bandit -r app scripts -c pyproject.toml
python -m pip_audit -r requirements.txt
python -m pytest -q
python -m compileall -q app scripts tests
```

For geometry changes, also run the real-image corpus benchmark and inspect its
HTML overlays:

```powershell
python scripts/benchmark_corpus.py --corpus C:\path\to\corpus
```

Do not commit generated builds, benchmark output, user images, secrets, or
machine-specific paths. Keep processing-engine changes covered by synthetic
geometry tests and DXF/SVG round-trip checks.
