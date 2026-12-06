"""Inference + per-prediction explanation for the linear model."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from . import LABEL_NAMES

DEFAULT = Path(__file__).resolve().parents[2] / "models" / "classical.joblib"


def load(path=DEFAULT):
    return joblib.load(path)


def _scores(pipe, text):
    X = pipe.named_steps["features"].transform([text])
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "decision_function"):
        s = np.ravel(clf.decision_function(X))
        e = np.exp(s - s.max()); p = e / e.sum()  # softmax of margins: a ranking aid, NOT a calibrated probability
    else:
        p = np.ravel(clf.predict_proba(X))
    return X, p


def predict(pipe, text: str, top_k: int = 8) -> dict:
    X, p = _scores(pipe, text)
    clf = pipe.named_steps["clf"]
    classes = list(clf.classes_)
    i = int(np.argmax(p))
    out = {"label": classes[i], "name": LABEL_NAMES[classes[i]],
           "scores": {c: float(v) for c, v in zip(classes, p)}, "evidence": []}
    if hasattr(clf, "coef_"):
        feats = pipe.named_steps["features"]
        names = feats.get_feature_names_out()
        coef = clf.coef_[i] if clf.coef_.shape[0] > 1 else clf.coef_[0]
        contrib = X.multiply(coef).tocoo()
        order = np.argsort(-contrib.data)[:top_k]
        out["evidence"] = [(str(names[contrib.col[j]]).split("__")[-1], float(contrib.data[j])) for j in order]
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Identify the dialect of Arabic text")
    ap.add_argument("text", nargs="+")
    ap.add_argument("--model", default=str(DEFAULT))
    a = ap.parse_args()
    pipe = load(a.model)
    for t in a.text:
        r = predict(pipe, t)
        print(f"{r['label']} ({r['name']})\t{t}")
        print("   scores:", {k: round(v, 2) for k, v in r["scores"].items()})
        print("   evidence:", ", ".join(f"'{f}'" for f, _ in r["evidence"]))


if __name__ == "__main__":
    main()
