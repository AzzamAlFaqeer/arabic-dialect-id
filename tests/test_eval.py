from dialectid.evaluate import macro_f1, full_report, bootstrap_ci
from dialectid import LABELS

def test_perfect():
    y = LABELS * 4
    assert macro_f1(y, y) == 1.0
    lo, hi = bootstrap_ci(y, y, n=50)
    assert lo == hi == 1.0

def test_report_shapes():
    y = ["EGY", "GLF", "EGY", "MSA"]
    r = full_report(y, ["EGY", "EGY", "EGY", "MSA"], with_ci=False)
    assert r["n"] == 4 and 0 < r["macro_f1"] < 1
    assert len(r["confusion_matrix"]["rows_true_cols_pred"]) == 5
