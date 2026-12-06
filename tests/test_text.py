from dialectid.text import normalize
import pytest

def test_light_removes_noise():
    assert normalize("@user شكراااااا https://x.co/a ١٢٣") == "شكراا 123"

def test_keeps_dialect_spelling_in_light_but_not_heavy():
    assert normalize("على مصر", "light") == "على مصر"
    assert normalize("على", "heavy") == "علي"

def test_tashkeel_tatweel():
    assert normalize("مَرْحَبَـا") == "مرحبا"

def test_bad_level():
    with pytest.raises(ValueError):
        normalize("x", "nope")

def test_none_only_spaces():
    assert normalize("  a   b ", "none") == "a b"
