import pandas as pd
from dialectid.data import _fingerprint

def test_fingerprint_ignores_spelling_noise():
    assert _fingerprint("شكراااا للجميع!") == _fingerprint("شكراا  للجميع!")
    assert _fingerprint("أحمد") == _fingerprint("احمد")
