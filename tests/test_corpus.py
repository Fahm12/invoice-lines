import csv

from src import corpus


def test_build_is_deterministic():
    first = corpus.build(seed=7)[1]
    second = corpus.build(seed=7)[1]
    assert first == second


def test_every_class_is_represented():
    _, rows = corpus.build()
    counts = {cls: sum(1 for r in rows if r["label"] == cls) for cls in corpus.CLASSES}
    assert all(count > 100 for count in counts.values()), counts
    assert len(rows) > 3000


def test_suppliers_do_not_straddle_the_split():
    vendors, rows = corpus.build()
    by_vendor = {v["vendor"]: v["split"] for v in vendors}
    for row in rows:
        assert row["split"] == by_vendor[row["vendor"]]


def test_test_suppliers_use_wording_the_train_split_never_saw():
    """The point of the split: some totals labels are words the rules have not read."""
    train_labels = {label for group in corpus.TRAIN_LABELS["totals"].values() for label in group}
    unseen = [label for group in corpus.TEST_LABELS["totals"].values() for label in group]
    fresh = [label for label in unseen if not any(label in known or known in label for known in train_labels)]
    assert len(fresh) >= 2, fresh


def test_committed_corpus_matches_a_fresh_build():
    _, rows = corpus.build()
    with (corpus.DATA / "corpus.csv").open(encoding="utf-8") as fh:
        committed = list(csv.DictReader(fh))
    assert committed == rows[:len(committed)]
    assert len(committed) == len(rows)


def test_arabic_digit_style_is_used_somewhere():
    vendors, rows = corpus.build()
    assert any(v["digits"] for v in vendors)
    assert any(any(ch in row["line"] for ch in corpus.AR_DIGITS) for row in rows)
