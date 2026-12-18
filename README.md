# Arabic invoice line classifier

Before an invoice extractor can read a line it has to know what the line is: a
heading, a header field, a line item, a total, or footer text. The extractor in
[arabic-invoice-extractor](https://github.com/Fahm12/arabic-invoice-extractor)
does that with a keyword list, and the list works perfectly on the suppliers it
was written for.

This repo measures what happens to that list on a supplier it has never seen,
and puts a small model behind it.

**العربية:** شرح بالعربي في نهاية الملف ([اضغط هنا](#بالعربي)).

## The question

Same lines, same five classes, two labellers:

* a **rule list** of the kind a real extractor carries: a label list per section, first match wins, and a fallback that calls anything with two amounts a line item
* a **linear model** over word tokens, character n-grams and format markers (how many amounts, is there a percent, a date, a colon, a currency, Arabic-Indic or Latin digits)

The test set is 12 suppliers whose totals and header labels use wording the
training suppliers never used: `المجموع الكلي` where training only had `الإجمالي`,
`البطاقة الضريبية` where training only had `الرقم الضريبي`. That is the whole
experiment. A rule list cannot read a word it was never given; the question is
whether a model can, and at what cost.

## What it does

| class | example line |
| --- | --- |
| `title` | `فاتورة خدمة` |
| `header` | `تاريخ الإصدار 04/12/2026` |
| `item` | `نسخ احتياطي شهري 12 45.00 540.00` |
| `totals` | `قيمة الضريبة المضافة 260.40` |
| `footer` | `ورقة 1` |

Demo: **https://fahm12.github.io/invoice-lines/** , paste the text of an invoice,
get a class and a confidence per line, plus a check of whether the item rows add
up to the total rows. Everything runs in the browser from `docs/model.json`
(1,599 coefficients); no text leaves the page.

![The demo labelling a held-out supplier's invoice](docs/screenshot.png)

The invoice in that screenshot uses the held-out suppliers' wording (`كود المستند`,
`مقدم الخدمة`, `مجموع البنود`, `المبلغ النهائي`), so the model never read those labels
while training.

## The data, honestly

`src/corpus.py` generates it, seed 7: 40 suppliers, 6 invoices each, 240
invoices, **3,652 lines**. Each supplier has its own label wording, digit style,
column order, separator and currency; 35% of them print Arabic-Indic digits.
28 suppliers are the training set, 12 are held out and share no totals or header
wording with it.

**These are not real invoices.** They are drawn from a generator, so the text is
cleaner than anything a scanner produces: no stamps, no skewed columns, no OCR
noise, no multi-page tables. What the numbers below measure is how each approach
copes with a new supplier's wording, not how it would do on a real scan. A real
batch needs an accountant's files and their permission, and that is the next
step, not something this README can claim.

## Numbers

Two test sets, because they answer different questions:

* **seen**: 497 lines from held-out invoices of the 28 training suppliers
* **unseen**: 1,098 lines from the 12 suppliers nobody saw

| labeller | seen acc | seen macro F1 | unseen acc | unseen macro F1 |
| --- | --- | --- | --- | --- |
| always the most common class | 0.338 | 0.101 | 0.332 | 0.100 |
| rule list | **1.000** | **1.000** | 0.596 | 0.592 |
| model, word tokens only | 0.998 | 0.996 | 0.787 | 0.717 |
| model, character n-grams only | 0.998 | 0.996 | 0.789 | 0.635 |
| model, format markers only | 0.887 | 0.886 | 0.694 | 0.608 |
| model, all three | 0.998 | 0.996 | 0.826 | 0.704 |
| model, all three plus the line above and below | 1.000 | 1.000 | 0.853 | 0.771 |
| rules first, model for what they miss | 1.000 | 1.000 | 0.897 | 0.846 |
| **the model that ships** | 0.968 | 0.977 | **0.908** | **0.880** |

The first eight rows are trained on the same 2,057 lines, so they compare. The
last row is the pruned model in `docs/model.json`, refit on all 2,554 lines from
the 28 seen suppliers; it is the one whose accuracy the demo actually shows, and
it is measured on the same 1,098 unseen lines.

Per class for the shipped model on the 12 unseen suppliers:

| class | precision | recall | F1 | lines |
| --- | --- | --- | --- | --- |
| title | 1.000 | 0.917 | 0.957 | 72 |
| header | 0.919 | 1.000 | 0.958 | 364 |
| item | 0.977 | 0.924 | 0.950 | 278 |
| totals | 0.793 | 0.988 | 0.880 | 245 |
| footer | 1.000 | 0.489 | 0.657 | 139 |

## Where the rules lose

The rule list scores 1.000 on the suppliers it was written for and 0.596 on the
next 12. **72% of unseen lines fall through to the structural fallback**, and the
fallback only knows one thing: two amounts means a line item.

Confusion matrix on the unseen suppliers, rows are the truth:

| truth | title | header | item | totals | footer |
| --- | --- | --- | --- | --- | --- |
| title | 36 | 0 | 0 | 0 | 36 |
| header | 0 | 53 | 121 | 0 | 190 |
| item | 0 | 0 | 278 | 0 | 0 |
| totals | 0 | 0 | 0 | 148 | 97 |
| footer | 0 | 0 | 0 | 0 | 139 |

Header recall is 0.146: 190 header lines become footer text and 121 become line
items, because the supplier prints `جهة التعاقد` where the list has `اسم العميل`.
Nothing is wrong with the rule, it just never read that word. This is the number
an extractor owner should see before deciding the rules are done.

## Where the model loses

Footer recall is 0.489: 63 of 139 footer lines are called totals. A greeting with
no number in it, sitting directly under the total row, looks like a total. The
model reads one line and its two neighbours, and the neighbour says "total", so
it follows. Item lines are the next weakest at 0.924: 21 of them are called
header, which is what a line item with a single amount and no unit looks like.

The fix is not more text. It is position: the first line of a page, the last line,
and the distance from the totals block are features the model does not have,
because the corpus stores lines without their place on the page. That is the
honest next step, and it would move the footer class before anything else.

## How to run

```bash
python -m src.corpus      # regenerate data/corpus.csv (deterministic, seed 7)
python -m src.train       # ablations, metrics, and docs/model.json
python -m pytest -q       # 27 tests
```

The demo is static. Serve the folder and open `docs/index.html`:

```bash
python -m http.server 8000 --directory docs
```

Tests worth naming: `tests/test_rules.py` pins the rule failures on purpose, so
nobody "fixes" the comparison by quietly adding the test suppliers' wording to
the keyword list. `tests/test_parity.py` runs the browser scorer under node and
holds it to the Python scorer within 1e-6, so the numbers in the demo are the
numbers in this README.

## Files

```
src/corpus.py     the generator and the supplier split
src/features.py   tokens: words, character n-grams, format markers
src/rules.py      the rule list and its structural fallback
src/train.py      splits, ablations, confusion matrices, model export
src/scorer.py     scoring from docs/model.json (same maths as the browser)
docs/             the demo: index.html, app.js, scorer.js, model.json
reports/metrics.json  every number in this README, machine readable
```

## بالعربي

المشكلة: مستخرج الفواتير يحتاج أن يعرف نوع كل سطر قبل أن يقرأه. القواعد المكتوبة
على موردين معروفين تنجح معهم بنسبة 1.000، وتنزل إلى 0.596 مع موردين جدد، لأن
المورد الجديد يكتب «المجموع الكلي» بدل «الإجمالي» و«البطاقة الضريبية» بدل «الرقم
الضريبي»، والقواعد لا تعرف كلمة لم تُكتب لها. 72% من سطور الموردين الجدد تسقط
إلى القاعدة الاحتياطية، وهي تعرف شيئًا واحدًا: سطر فيه رقمان يعني صنفًا.

الحل المقاس هنا: نموذج صغير يقرأ السطر ومعه السطر السابق واللاحق، ويتعلم من شكل
السطر (عدد الأرقام، وجود نسبة أو تاريخ أو نقطتين) كما يتعلم من الكلمات. النتيجة
على 12 موردًا لم يرهم: دقة 0.908 وF1 0.880، مقابل 0.596 للقواعد وحدها. وأفضل من
الاثنين معًا: القواعد أولًا، والنموذج لما تسقطه القواعد، بدقة 0.897.

أضعف نقطة: سطر تذييل بلا أرقام تحت سطر الإجمالي يُقرأ كإجمالي (استرجاع 0.489
لفئة التذييل). السبب أن النموذج لا يعرف موضع السطر في الصفحة، وهذا ما أضيفه بعد ذلك.

البيانات مولّدة بـ`src/corpus.py` وليست فواتير حقيقية: 40 موردًا و3,652 سطرًا،
28 موردًا للتدريب و12 مخفيين بكلمات مختلفة. ما تقيسه الأرقام هو القدرة على
التعامل مع مورد جديد، وليس مع فاتورة ممسوحة ضوئيًا.
