"""Score lines with the exported model (the same arithmetic as docs/scorer.js)."""
from __future__ import annotations

import json
import math
from pathlib import Path

from src.features import tfidf_vector, tokens as tokenise

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "docs" / "model.json"


def load(path: Path | None = None) -> dict:
    model = json.loads((path or MODEL_PATH).read_text(encoding="utf-8"))
    model["_index"] = {name: i for i, name in enumerate(model["features"])}
    return model


def score(model: dict, line: str, prev: str = "", nxt: str = "", index: dict | None = None) -> dict:
    """Score one line, with the line above and below as context when given."""
    index = index or model.get("_index") or {n: i for i, n in enumerate(model["features"])}
    token_list = (tokenise(line, "full")
                  + ["p:" + t for t in tokenise(prev, "full")]
                  + ["n:" + t for t in tokenise(nxt, "full")])
    vector = tfidf_vector(token_list, index, model["idf"])
    logits = []
    for c, intercept in enumerate(model["intercept"]):
        row = model["coef"][c]
        logits.append(intercept + sum(w * x for w, x in zip(row, vector) if x))
    top = max(logits)
    exps = [math.exp(z - top) for z in logits]
    total = sum(exps)
    probs = {name: e / total for name, e in zip(model["classes"], exps)}
    label = max(probs, key=probs.get)
    return {"label": label, "confidence": probs[label], "probs": probs}
