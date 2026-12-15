# Kosmic Documentation (`kosmic-sim/kosmic-docs`)

Central architectural, theoretical, and developer documentation for the **Kosmic Collaboration** ecosystem, built with **Sphinx**, **MyST Markdown**, and **Furo**, and configured for **Read the Docs**.

## Local Build
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r docs/requirements.txt
make html
# Open docs/_build/html/index.html
```

## Deploying to Read the Docs
1. Push this repository to `kosmic-sim/kosmic-docs`.
2. Import the repository at [readthedocs.org](https://readthedocs.org) — `.readthedocs.yaml` is detected automatically.
3. Every push to `main` builds and publishes the documentation.
