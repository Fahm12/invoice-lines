"""The rule-based line labeller: what a keyword list does.

These are the kind of rules the Arabic invoice extractor uses - a label list
per section, first match wins, and a structural fallback that calls anything
with two or more amounts a line item. The label list is written from the
suppliers in the train split only, which is how a real rule set gets written:
you add the wording you have seen. `predict` returns the class and whether a
rule matched or the line fell through to the fallback.
"""
from __future__ import annotations

import re

from .features import normalize, number_tokens

TITLE_STARTS = ("فاتورة ضريبية", "فاتورة مبيعات", "إيصال استلام", "فاتورة")

HEADER_LABELS = (
    "رقم الفاتورة", "رقم المستند", "رقم الإيصال", "التاريخ", "تاريخ الفاتورة",
    "تاريخ الحركة", "المورد", "اسم الشركة", "البائع", "الرقم الضريبي",
    "رقم التسجيل الضريبي", "اسم العميل", "العميل", "اسم المشتري", "العنوان",
    "عنوان العميل", "طريقة الدفع", "شروط السداد",
)

TOTALS_LABELS = (
    "الإجمالي", "المجموع", "المستحق", "الصافي", "الضريبة", "ضريبة", "خصم",
    "الخصم", "الشحن", "قبل الضريبة", "مصاريف النقل",
)

FOOTER_LABELS = (
    "شكرا", "شكراً", "لا ترد", "صفحة", "ورقة", "نظام الحسابات", "للتواصل",
    "خدمة العملاء", "الأسعار", "تم الإصدار",
)


def has_amount(text: str) -> bool:
    return bool(number_tokens(text))


def predict(line: str) -> tuple[str, bool]:
    """Return (label, matched_by_a_rule)."""
    text = normalize(line)
    if not text:
        return "footer", False

    starts_title = any(text.startswith(prefix) for prefix in TITLE_STARTS)
    long_digits = re.search(r"\d{4,}", text) is not None
    if starts_title and ":" not in text and not long_digits:
        return "title", True

    if any(label in text for label in HEADER_LABELS):
        return "header", True

    if any(label in text for label in TOTALS_LABELS) and has_amount(text):
        return "totals", True

    if any(label in text for label in FOOTER_LABELS):
        return "footer", True

    # structural fallback: two or more amounts on one line is a line item
    if len(number_tokens(text)) >= 2:
        return "item", False
    return "footer", False
