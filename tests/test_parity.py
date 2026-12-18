import csv
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src import scorer

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_browser_scorer_matches_python():
    model = scorer.load()
    with (ROOT / "data" / "corpus.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    sample = rows[::97][:40]
    triples = []
    for row in sample:
        i = rows.index(row)
        prev = rows[i - 1]["line"] if i and rows[i - 1]["invoice"] == row["invoice"] else ""
        nxt = rows[i + 1]["line"] if i + 1 < len(rows) and rows[i + 1]["invoice"] == row["invoice"] else ""
        triples.append([row["line"], prev, nxt])
    python_probs = [scorer.score(model, line, prev, nxt)["probs"] for line, prev, nxt in triples]
    out = subprocess.run(["node", str(ROOT / "tests" / "parity.js")],
                         input=json.dumps(triples), capture_output=True, text=True, check=True)
    browser_probs = json.loads(out.stdout)
    worst = max(abs(a[c] - b[c]) for a, b in zip(python_probs, browser_probs) for c in a)
    assert worst < 1e-6, worst


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("name", ["app.js", "scorer.js"])
def test_browser_scripts_parse(name):
    """A syntax error in the demo is a broken page, not a broken test."""
    result = subprocess.run(["node", "--check", str(ROOT / "docs" / name)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
