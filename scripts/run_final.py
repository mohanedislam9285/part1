"""Run the CNN-LSTM-only final-submission pipeline (model + analyses + report).

Equivalent to::

    python -m pm25_project.cli final --config src/configs/project.yaml

The assigned CNN-LSTM is the only learned model trained, evaluated and reported.
The reserved future holdout is **never** evaluated here: it was already accessed
earlier in the project, so this run neither evaluates nor reports it and no
untouched final test remains.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pm25_project.cli import main  # noqa: E402

CONFIG = str(ROOT / "src" / "configs" / "project.yaml")


if __name__ == "__main__":
    raise SystemExit(main(["final", "--config", CONFIG, *sys.argv[1:]]))
