import math

from src import features


def test_normalize_maps_arabic_digits_and_separators():
    assert features.normalize("١٢٣٬٤٥٦٫٧٨ ج.م") == "123,456.78 ج.م"
    assert features.normalize("  سطر\n\tثانٍ  ") == "سطر ثانٍ"


def test_number_tokens_keep_thousands_separators():
    assert features.number_tokens(features.normalize("الإجمالي ١٠٤٬٠٢٥٫٠٠")) == ["104,025.00"]
    assert len(features.number_tokens("بند 2 32,500.00 65,000.00")) == 3


def test_token_modes_are_prefixed():
    line = "الإجمالي قبل الضريبة 91,250.00"
    assert all(t.startswith("w:") for t in features.tokens(line, "words"))
    assert all(t.startswith("c:") for t in features.tokens(line, "chars"))
    assert all(t.startswith("fmt:") for t in features.tokens(line, "format"))
    full = features.tokens(line, "full")
    assert {"w:", "c:", "fmt:"} == {t[:len(p)] for t in full for p in ("w:", "c:", "fmt:") if t.startswith(p)}


def test_char_ngrams_cover_lengths_two_to_four():
    grams = features.char_ngrams("1234")
    assert sorted({len(g) for g in grams}) == [2, 3, 4]


def test_tfidf_vector_is_unit_length():
    vector = features.tfidf_vector(["a", "b", "a"], {"a": 0, "b": 1}, [1.5, 2.0])
    assert math.isclose(sum(v * v for v in vector), 1.0, rel_tol=1e-12)
    assert math.isclose(vector[0], (1 + math.log(2)) * 1.5 / math.hypot((1 + math.log(2)) * 1.5, 2.0))
