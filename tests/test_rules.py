from src import rules


def test_known_header_label_is_a_header():
    label, matched = rules.predict("رقم الفاتورة: INV-2026-0451")
    assert (label, matched) == ("header", True)


def test_known_totals_label_with_an_amount_is_totals():
    assert rules.predict("الإجمالي 104,025.00") == ("totals", True)


def test_line_item_falls_through_to_the_structural_rule():
    assert rules.predict("لابتوب نيل بوك برو 14 2 32,500.00 65,000.00") == ("item", False)


def test_a_title_line_is_a_title():
    assert rules.predict("فاتورة ضريبية") == ("title", True)


def test_unknown_totals_wording_with_one_amount_misses():
    """A supplier's own word for the total is not in the list, so the rule misses.

    This is the failure the model has to cover, and the test pins it so nobody
    "fixes" it by quietly adding the test supplier's wording to the list.
    """
    assert rules.predict("مجموع البنود 1,860.00") == ("footer", False)


def test_unknown_header_wording_lands_in_the_wrong_bucket():
    """Two numbers on a header line make the fallback call it an item; one makes it a footer.

    Both are the measured failure in the confusion matrix, not a bug to hide.
    """
    assert rules.predict("كود المستند: 2026/118") == ("item", False)
    assert rules.predict("جهة التعاقد شركة الدلتا للتجارة") == ("footer", False)


def test_blank_line_is_a_footer_and_not_a_rule_hit():
    assert rules.predict("   ") == ("footer", False)
