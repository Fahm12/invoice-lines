import json
import math
from pathlib import Path

import pytest

from src import scorer
from src.corpus import CLASSES

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def model():
    return scorer.load()


def test_model_shape(model):
    assert model["classes"] == CLASSES
    size = len(model["features"])
    assert size == len(model["idf"]) == len(model["features"])
    assert all(len(row) == size for row in model["coef"])
    assert all(math.isfinite(w) for row in model["coef"] for w in row)


def test_probabilities_sum_to_one(model):
    result = scorer.score(model, "الإجمالي 1,234.00")
    assert math.isclose(sum(result["probs"].values()), 1.0, rel_tol=1e-9)
    assert result["label"] in CLASSES


def test_a_line_item_is_an_item(model):
    result = scorer.score(model, "ورق تصوير A4 رزمة 500 40 145.00 5,800.00",
                          "اسم العميل: شركة النيل", "الإجمالي قبل الضريبة 5,800.00")
    assert result["label"] == "item"


def test_a_totals_line_is_totals(model):
    result = scorer.score(model, "ضريبة القيمة المضافة 14% 1,706.60",
                          "ورق تصوير 40 145.00 5,800.00", "الإجمالي 13,896.60")
    assert result["label"] == "totals"


def test_the_exported_model_beats_the_rules_on_unseen_suppliers():
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    rules = metrics["models"]["rules"]["unseen"]["accuracy"]
    exported = metrics["exported"]["unseen"]["accuracy"]
    hybrid = metrics["models"]["hybrid"]["unseen"]["accuracy"]
    assert rules < 0.70
    assert exported > 0.85
    assert hybrid > exported - 0.02


def test_context_helps_over_a_single_line():
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    single = metrics["models"]["ml_full"]["unseen"]["macro_f1"]
    contextual = metrics["models"]["ml_full_ctx"]["unseen"]["macro_f1"]
    assert contextual > single
