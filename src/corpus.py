"""Build the synthetic Arabic invoice-line corpus.

Every invoice is drawn from a *vendor style*: a set of label wordings, a digit
style (Latin or Arabic-Indic), a column order and a footer. Vendors are split
into a train group and a held-out group, and the two groups never share a
totals label or a header label. That is the point of the corpus: a rule list
written for the suppliers you have seen has to cope with wording it has never
read, and so does a model.

    python src/corpus.py            # writes data/corpus.csv + data/corpus_meta.json
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

CLASSES = ["title", "header", "item", "totals", "footer"]
AR_DIGITS = "٠١٢٣٤٥٦٧٨٩"

# ---------------------------------------------------------------- label pools
# Train vendors only use these wordings; test vendors only use TEST_LABELS.
TRAIN_LABELS = {
    "title": ["فاتورة ضريبية", "فاتورة مبيعات", "إيصال استلام نقدية", "فاتورة"],
    "header": {
        "number": ["رقم الفاتورة", "رقم المستند", "رقم الإيصال"],
        "date": ["التاريخ", "تاريخ الفاتورة", "تاريخ الحركة"],
        "vendor": ["المورد", "اسم الشركة", "البائع"],
        "vendor_tax": ["الرقم الضريبي", "رقم التسجيل الضريبي"],
        "customer": ["اسم العميل", "العميل", "اسم المشتري"],
        "address": ["العنوان", "عنوان العميل"],
        "payment": ["طريقة الدفع", "شروط السداد"],
    },
    "totals": {
        "subtotal": ["الإجمالي قبل الضريبة", "المجموع قبل الضريبة"],
        "vat": ["ضريبة القيمة المضافة", "الضريبة المضافة"],
        "discount": ["خصم", "الخصم"],
        "shipping": ["الشحن", "مصاريف النقل"],
        "total": ["الإجمالي", "المجموع", "المستحق"],
    },
    "footer": [
        "شكراً لتعاملكم معنا",
        "البضاعة المباعة لا ترد ولا تستبدل",
        "صفحة {n} من {m}",
        "تم الإصدار بواسطة نظام الحسابات",
        "للتواصل: 01012345678",
        "الأسعار بالجنيه المصري",
    ],
}

TEST_LABELS = {
    "title": ["فاتورة ضريبية إلكترونية", "مطالبة مالية", "إشعار مديونية", "فاتورة خدمة"],
    "header": {
        "number": ["فاتورة رقم", "مسلسل الفاتورة", "كود المستند"],
        "date": ["تاريخ الإصدار", "تاريخ التحرير", "يوم الإصدار"],
        "vendor": ["جهة الإصدار", "مقدم الخدمة", "المُنشئ"],
        "vendor_tax": ["الرقم الضريبي للمورد", "رقم البطاقة الضريبية"],
        "customer": ["جهة التعاقد", "المطلوب منه", "الزبون"],
        "address": ["مقر العميل", "العنوان البريدي"],
        "payment": ["طريقة السداد", "نظام الدفع"],
    },
    "totals": {
        "subtotal": ["مجموع البنود", "القيمة قبل الضريبة"],
        "vat": ["قيمة الضريبة المضافة", "ضريبة المبيعات"],
        "discount": ["الخصم الممنوح", "حسم"],
        "shipping": ["قيمة النقل", "أجرة التوصيل"],
        "total": ["المجموع الكلي", "الصافي المستحق", "المبلغ النهائي"],
    },
    "footer": [
        "شاكرين ثقتكم",
        "لا يقبل الاسترجاع بعد 14 يوم",
        "ورقة {n}",
        "أُنشئت آلياً بواسطة النظام",
        "خدمة العملاء: 0223456789",
        "الأسعار تشمل ضريبة القيمة المضافة",
    ],
}

# ------------------------------------------------------------------ vocab pools
VENDOR_A = ["النيل", "الدلتا", "الأمل", "الصفا", "النور", "الوادي", "المروة", "السلام",
            "الرواد", "المستقبل", "الرياض", "الفجر", "الجزيرة", "الواحة", "المدينة", "البركة",
            "الأندلس", "القمة", "الراية", "النسر"]
VENDOR_B = ["للتقنية", "للتوريدات", "للتجارة", "للخدمات", "للأجهزة المكتبية", "للمقاولات",
            "للاستيراد والتصدير", "للحلول الرقمية", "للصناعة", "للشحن"]
VENDOR_FORM = ["شركة", "مؤسسة", "شركة", "مؤسسة", "شركة"]

PRODUCTS = ["لابتوب نيل بوك برو 14", "شاشة نيل فيو 27", "طابعة ليزر أحادية", "ورق تصوير A4 رزمة 500",
            "حبر طابعة أسود", "دباسة مكتب", "أظرف بريد كبيرة", "كرسي مكتب دوار", "مكتب خشبي 140 سم",
            "كابل شبكة 3 متر", "راوتر واي فاي", "هارد خارجي 1 تيرا", "ماوس لاسلكي", "كيبورد عربي",
            "بطارية سيارة 70 أمبير", "لمبة ليد 12 وات", "مكيف سبليت 1.5 حصان", "فلتر مياه 5 مراحل",
            "جهاز بصمة حضور", "كاميرا مراقبة 2 ميجا", "نظام نقاط بيع", "ترخيص برنامج محاسبة",
            "خدمة صيانة شهرية", "أعمال تركيب وتشغيل", "اشتراك استضافة سنوي", "نسخ احتياطي شهري",
            "دورة تدريبية أونلاين", "استشارة ضريبية", "خدمة توصيل", "أكياس تغليف 100 قطعة",
            "مناديل ورقية كرتونة", "صابون سائل جالون", "قفازات طبية علبة", "كحول إيثيليك 5 لتر",
            "حبر ختم", "ملف أرشيف", "دفتر يومية", "قلم جاف علبة", "لوحة مفاتيح مرنة", "شاحن متعدد"]

UNITS = ["قطعة", "علبة", "رزمة", "عبوة", "كرتونة", "عدد", "نسخة", "شهر", "سنة", "ساعة"]

CURRENCIES = ["ج.م", "EGP", "جنيه", "LE", ""]

SEPS = [" ", " | ", "  ", "\t"]

STYLES = ("plain", "colon", "padded")


def to_arabic_digits(text: str) -> str:
    out = []
    for ch in text:
        if "0" <= ch <= "9":
            out.append(AR_DIGITS[ord(ch) - 48])
        elif ch == ",":
            out.append("٬")
        elif ch == ".":
            out.append("٫")
        elif ch == "%":
            out.append("٪")
        else:
            out.append(ch)
    return "".join(out)


def money(value: float, digits: bool) -> str:
    text = f"{value:,.2f}"
    return to_arabic_digits(text) if digits else text


def _style_value(key: str, rng: random.Random, digits: bool) -> str:
    if key == "number":
        prefix = rng.choice(["INV", "SF", "AM", "NUR", "TX", "BL"])
        text = f"{prefix}-{rng.randint(2024, 2026)}-{rng.randint(1, 9999):04d}"
        return to_arabic_digits(text) if digits else text
    if key == "date":
        if rng.random() < 0.5:
            text = f"{rng.randint(2025, 2026)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        else:
            text = f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(2025, 2026)}"
        return to_arabic_digits(text) if digits else text
    if key == "vendor_tax":
        text = str(rng.randint(100000000, 999999999))
        return to_arabic_digits(text) if digits else text
    if key == "vendor":
        return f"{rng.choice(VENDOR_FORM)} {rng.choice(VENDOR_A)} {rng.choice(VENDOR_B)}"
    if key == "customer":
        return f"{rng.choice(VENDOR_FORM)} {rng.choice(VENDOR_A)} {rng.choice(VENDOR_B)}"
    if key == "address":
        return rng.choice(["القاهرة، مدينة نصر", "الجيزة، الدقي", "الإسكندرية، سموحة",
                           "طنطا، شارع البحر", "كفر الشيخ، وسط البلد", "المنصورة، المشاية"])
    return rng.choice(["تحويل بنكي", "نقدي", "شيك", "آجل 30 يوم"])


def _render(label: str, value: str, style: str) -> str:
    if style == "colon":
        return f"{label}: {value}"
    if style == "padded":
        return f"{label}    {value}"
    return f"{label} {value}"


def make_invoice(vendor: dict, rng: random.Random) -> list[tuple[str, str]]:
    """One invoice as a list of (line, label) pairs."""
    lab = vendor["labels"]
    digits = vendor["digits"]
    style = vendor["style"]
    cur = vendor["currency"]
    sep = vendor["sep"]
    lines: list[tuple[str, str]] = []

    title = rng.choice(lab["title"])
    if rng.random() < 0.4:
        title = f"{title} - {vendor['name']}"
    lines.append((title, "title"))

    header_keys = ["number", "date", "vendor", "vendor_tax", "customer", "customer_tax"]
    rng.shuffle(header_keys)
    header_keys = header_keys[: rng.randint(4, 6)]
    for key in header_keys:
        if key == "customer_tax":
            label = rng.choice(lab["header"]["vendor_tax"])
            value = _style_value("vendor_tax", rng, digits)
        else:
            label = rng.choice(lab["header"][key])
            value = _style_value(key, rng, digits)
        lines.append((_render(label, value, style), "header"))

    items = []
    for _ in range(rng.randint(2, 6)):
        qty = rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 25, 40])
        price = round(rng.uniform(12, 9000), 2)
        items.append((rng.choice(PRODUCTS), qty, price, round(qty * price, 2)))
        if rng.random() < 0.35:
            desc = f"{items[-1][0]} {rng.choice(UNITS)}"
            items[-1] = (desc, qty, price, items[-1][3])

    order = vendor["item_order"]
    for desc, qty, price, total in items:
        q = str(qty)
        parts = {
            "desc": desc,
            "qty": to_arabic_digits(q) if digits else q,
            "price": money(price, digits),
            "total": money(total, digits),
        }
        line = sep.join(parts[k] for k in order)
        if cur and rng.random() < 0.5:
            line = f"{line} {cur}"
        lines.append((line.strip(), "item"))

    subtotal = round(sum(i[3] for i in items), 2)
    rate = rng.choice([14, 14, 14, 5, 0])
    vat = round(subtotal * rate / 100, 2)
    total = round(subtotal + vat, 2)
    totals = [("subtotal", money(subtotal, digits))]
    if rate:
        totals.append(("vat", f"{rate}% {money(vat, digits)}" if rng.random() < 0.5 else money(vat, digits)))
    if rng.random() < 0.25:
        totals.append(("discount", money(round(rng.uniform(50, 900), 2), digits)))
    if rng.random() < 0.2:
        totals.append(("shipping", money(round(rng.uniform(25, 400), 2), digits)))
    totals.append(("total", money(total, digits)))
    for key, value in totals:
        label = rng.choice(lab["totals"][key])
        line = _render(label, value, style)
        if cur and rng.random() < 0.5:
            line = f"{line} {cur}"
        lines.append((line.strip(), "totals"))

    for _ in range(rng.randint(1, 3)):
        text = rng.choice(lab["footer"]).format(n=rng.randint(1, 3), m=rng.randint(1, 3))
        lines.append((to_arabic_digits(text) if digits else text, "footer"))

    return lines


def build(vendors_total: int = 40, invoices_per_vendor: int = 6, seed: int = 7):
    rng = random.Random(seed)
    vendors = []
    used_names = set()
    for i in range(vendors_total):
        side = "train" if i < int(vendors_total * 0.7) else "test"
        pools = TRAIN_LABELS if side == "train" else TEST_LABELS
        name = f"{rng.choice(VENDOR_FORM)} {rng.choice(VENDOR_A)} {rng.choice(VENDOR_B)}"
        while name in used_names:
            name = f"{rng.choice(VENDOR_FORM)} {rng.choice(VENDOR_A)} {rng.choice(VENDOR_B)}"
        used_names.add(name)
        labels = {
            "title": pools["title"],
            "header": pools["header"],
            "totals": pools["totals"],
            "footer": pools["footer"],
        }
        vendors.append({
            "vendor": f"V{i + 1:02d}",
            "split": side,
            "name": name,
            "digits": rng.random() < 0.35,
            "style": rng.choice(STYLES),
            "sep": rng.choice(SEPS),
            "item_order": rng.choice([
                ["desc", "qty", "price", "total"],
                ["desc", "qty", "price", "total"],
                ["qty", "desc", "price", "total"],
                ["desc", "price", "qty", "total"],
                ["total", "price", "qty", "desc"],
            ]),
            "currency": rng.choice(CURRENCIES),
            "labels": labels,
        })

    rows = []
    for vendor in vendors:
        for j in range(invoices_per_vendor):
            invoice_id = f"{vendor['vendor']}-{j + 1:02d}"
            for line, label in make_invoice(vendor, rng):
                rows.append({"invoice": invoice_id, "vendor": vendor["vendor"],
                             "split": vendor["split"], "line": line, "label": label})
    return vendors, rows


def main() -> None:
    vendors, rows = build()
    DATA.mkdir(exist_ok=True)
    with (DATA / "corpus.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["invoice", "vendor", "split", "line", "label"])
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "seed": 7,
        "vendors": [{k: v for k, v in vendor.items() if k != "labels"} for vendor in vendors],
        "counts": {cls: sum(1 for r in rows if r["label"] == cls) for cls in CLASSES},
        "rows": len(rows),
        "vendors_train": sum(1 for v in vendors if v["split"] == "train"),
        "vendors_test": sum(1 for v in vendors if v["split"] == "test"),
    }
    (DATA / "corpus_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta["counts"], ensure_ascii=False), "rows", len(rows))


if __name__ == "__main__":
    main()
