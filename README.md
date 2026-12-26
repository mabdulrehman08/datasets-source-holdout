# Source-aware evaluation splits with Hugging Face Datasets

A row-wise train/test split can put question variants derived from the same
document on both sides. This example uses synthetic QA rows to compare the
built-in row split against a deterministic source-level holdout. It checks
source overlap after saving and reloading a local DatasetDict, and verifies
that every input row is assigned exactly once.

Use Python 3.10+ and create an isolated environment:

```sh
python -m venv .venv
# Windows PowerShell
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python demo.py
# macOS / Linux
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo.py
```

The tests expect positive source overlap in the seeded row split and zero in
the grouped split. The demo uses 12 equally sized source groups and holds out
three. On real data, a fixed group count may produce an uneven row ratio.
Group by a canonical document identifier if the same source appears under
multiple IDs. Zero source overlap does not detect duplicate text across sources.

The run needs no credentials, model downloads, or hosted data. Temporary exports
are deleted after the check. See the [Datasets processing guide](https://huggingface.co/docs/datasets/process).
