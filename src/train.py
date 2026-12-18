"""Train and compare line labellers, then export the browser model.

    python -m src.train

Two test sets, because they answer different questions:

* seen   - invoices from the suppliers in the training set, held out by invoice
* unseen - every line from 12 suppliers neither the model nor the rule list saw,
           and whose totals and header labels use different wording

The rule list is written from the seen suppliers' wording, which is what a real
keyword extractor looks like: you add the wording you have seen. The gap
between its two scores is the point of the comparison.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src import rules
from src.corpus import CLASSES
from src.features import tokens as tokenise

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DOCS = ROOT / "docs"
REPORTS = ROOT / "reports"
SEED = 7
KEEP_PER_CLASS = 500
MODES = ("words", "chars", "format", "full", "full_ctx")


def load_rows():
    with (DATA / "corpus.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for i, row in enumerate(rows):
        row["_i"] = i
    return rows


def neighbours(rows, i):
    """The line above and below, only when they belong to the same invoice."""
    prev = rows[i - 1]["line"] if i > 0 and rows[i - 1]["invoice"] == rows[i]["invoice"] else ""
    nxt = rows[i + 1]["line"] if i + 1 < len(rows) and rows[i + 1]["invoice"] == rows[i]["invoice"] else ""
    return prev, nxt


def features(rows, i, mode):
    prev, nxt = neighbours(rows, i)
    if mode == "full_ctx":
        return (tokenise(rows[i]["line"], "full")
                + ["p:" + t for t in tokenise(prev, "full")]
                + ["n:" + t for t in tokenise(nxt, "full")])
    return tokenise(rows[i]["line"], mode)


def split_rows(rows):
    invoices = sorted({r["invoice"] for r in rows if r["split"] == "train"})
    rng = np.random.default_rng(SEED)
    held = set(rng.choice(invoices, size=int(len(invoices) * 0.2), replace=False).tolist())
    train = [r for r in rows if r["split"] == "train" and r["invoice"] not in held]
    seen = [r for r in rows if r["split"] == "train" and r["invoice"] in held]
    unseen = [r for r in rows if r["split"] == "test"]
    return train, seen, unseen


def metrics(y_true, y_pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, zero_division=0)
    return {
        "accuracy": round(float(np.mean(np.array(y_true) == np.array(y_pred))), 4),
        "macro_f1": round(float(np.mean(f1)), 4),
        "per_class": {
            label: {"precision": round(float(precision[i]), 4),
                    "recall": round(float(recall[i]), 4),
                    "f1": round(float(f1[i]), 4),
                    "support": int(support[i])}
            for i, label in enumerate(CLASSES)
        },
    }


def majority_baseline(train, test):
    from collections import Counter
    top = Counter(r["label"] for r in train).most_common(1)[0][0]
    return metrics([r["label"] for r in test], [top] * len(test))


def fit_ml(rows, train, mode):
    analyzer = lambda doc: features(rows, int(doc), mode)
    vectorizer = TfidfVectorizer(analyzer=analyzer, min_df=2, sublinear_tf=True, norm="l2")
    X = vectorizer.fit_transform([str(r["_i"]) for r in train])
    model = LogisticRegression(max_iter=3000, C=1.0, random_state=SEED)
    model.fit(X, [r["label"] for r in train])
    return vectorizer, model


def predict_ml(rows, vectorizer, model, part):
    return list(model.predict(vectorizer.transform([str(r["_i"]) for r in part])))


def predict_rules(part):
    return [rules.predict(r["line"])[0] for r in part]


def predict_hybrid(rows, vectorizer, model, part):
    ml = predict_ml(rows, vectorizer, model, part)
    out = []
    for row, ml_label in zip(part, ml):
        label, matched = rules.predict(row["line"])
        out.append(label if matched else ml_label)
    return out


def export_model(vectorizer, model) -> dict:
    """Keep the strongest coefficients per class, with their idf values."""
    order = [list(model.classes_).index(name) for name in CLASSES]
    classes = CLASSES
    vocab = vectorizer.vocabulary_
    idf = vectorizer.idf_
    keep: set[int] = set()
    for row in model.coef_:
        keep.update(int(i) for i in np.argsort(-np.abs(row))[:KEEP_PER_CLASS])
    kept = sorted(keep)
    names = [None] * len(kept)
    for token, pos in vocab.items():
        if pos in keep:
            names[kept.index(pos)] = token
    return {
        "classes": classes,
        "features": names,
        "idf": [round(float(idf[i]), 6) for i in kept],
        "coef": [[round(float(model.coef_[c][i]), 6) for i in kept] for c in order],
        "intercept": [round(float(model.intercept_[c]), 6) for c in order],
        "kept_per_class": KEEP_PER_CLASS,
    }


def exported_predictions(rows, payload, part):
    """The pruned model that actually ships to the browser, line by line."""
    index = {name: i for i, name in enumerate(payload["features"])}
    from src.scorer import score as score_line
    preds, probs = [], []
    for row in part:
        prev, nxt = neighbours(rows, row["_i"])
        result = score_line(payload, row["line"], prev, nxt, index=index)
        preds.append(result["label"])
        probs.append(result["confidence"])
    return preds, probs


def main() -> None:
    rows = load_rows()
    train, seen, unseen = split_rows(rows)
    print(f"train {len(train)} / seen {len(seen)} / unseen {len(unseen)}")

    results: dict = {
        "splits": {
            "train": len(train), "seen": len(seen), "unseen": len(unseen),
            "train_vendors": len({r["vendor"] for r in train}),
            "unseen_vendors": len({r["vendor"] for r in unseen}),
        },
        "models": {}, "confusion": {}, "classes": CLASSES,
        "majority": {"seen": majority_baseline(train, seen),
                     "unseen": majority_baseline(train, unseen)},
    }

    rule_seen, rule_unseen = predict_rules(seen), predict_rules(unseen)
    results["models"]["rules"] = {
        "seen": metrics([r["label"] for r in seen], rule_seen),
        "unseen": metrics([r["label"] for r in unseen], rule_unseen),
    }
    results["rules_fallback_rate"] = {
        "seen": round(float(np.mean([not rules.predict(r["line"])[1] for r in seen])), 4),
        "unseen": round(float(np.mean([not rules.predict(r["line"])[1] for r in unseen])), 4),
    }
    results["confusion"]["rules_unseen"] = confusion_matrix(
        [r["label"] for r in unseen], rule_unseen, labels=CLASSES).tolist()

    fitted = {}
    for mode in MODES:
        vectorizer, model = fit_ml(rows, train, mode)
        fitted[mode] = (vectorizer, model)
        pred_seen = predict_ml(rows, vectorizer, model, seen)
        pred_unseen = predict_ml(rows, vectorizer, model, unseen)
        results["models"][f"ml_{mode}"] = {
            "features": int(len(vectorizer.vocabulary_)),
            "seen": metrics([r["label"] for r in seen], pred_seen),
            "unseen": metrics([r["label"] for r in unseen], pred_unseen),
        }
        if mode == "full_ctx":
            results["confusion"]["ml_ctx_unseen"] = confusion_matrix(
                [r["label"] for r in unseen], pred_unseen, labels=CLASSES).tolist()

    vectorizer, model = fitted["full_ctx"]
    results["models"]["hybrid"] = {
        "seen": metrics([r["label"] for r in seen],
                        predict_hybrid(rows, vectorizer, model, seen)),
        "unseen": metrics([r["label"] for r in unseen],
                          predict_hybrid(rows, vectorizer, model, unseen)),
    }

    # the model that ships: refit on every line from the seen suppliers
    all_train = [r for r in rows if r["split"] == "train"]
    vec_all, model_all = fit_ml(rows, all_train, "full_ctx")
    payload = export_model(vec_all, model_all)
    payload["trained_on"] = len(all_train)
    DOCS.mkdir(exist_ok=True)
    (DOCS / "model.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    pred_seen, conf_seen = exported_predictions(rows, payload, seen)
    pred_unseen, conf_unseen = exported_predictions(rows, payload, unseen)
    results["exported"] = {
        "features": len(payload["features"]),
        "seen": metrics([r["label"] for r in seen], pred_seen),
        "unseen": metrics([r["label"] for r in unseen], pred_unseen),
        "mean_confidence": {"seen": round(float(np.mean(conf_seen)), 4),
                            "unseen": round(float(np.mean(conf_unseen)), 4)},
    }
    results["confusion"]["exported_unseen"] = confusion_matrix(
        [r["label"] for r in unseen], pred_unseen, labels=CLASSES).tolist()

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'model':<14}{'seen acc':>10}{'seen F1':>10}{'unseen acc':>12}{'unseen F1':>11}")
    for name, block in list(results["models"].items()) + [("exported", results["exported"])]:
        print(f"{name:<14}{block['seen']['accuracy']:>10}{block['seen']['macro_f1']:>10}"
              f"{block['unseen']['accuracy']:>12}{block['unseen']['macro_f1']:>11}")
    print("shipped features:", len(payload["features"]))


if __name__ == "__main__":
    main()
