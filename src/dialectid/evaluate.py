from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from . import LABELS


def macro_f1(y_true, y_pred) -> float:
    present = [l for l in LABELS if l in set(y_true)]  # classes with support in the reference
    return float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))


def bootstrap_ci(y_true, y_pred, n: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI for macro-F1 (resampling sentences)."""
    rng = np.random.default_rng(seed)
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(yt), len(yt))
        vals.append(macro_f1(yt[idx], yp[idx]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def full_report(y_true, y_pred, with_ci: bool = True) -> dict:
    labels_present = [l for l in LABELS if l in set(y_true)]
    rep = classification_report(y_true, y_pred, labels=labels_present, output_dict=True, zero_division=0)
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": macro_f1(y_true, y_pred),
        "per_class": {l: {k: float(v) for k, v in rep[l].items()} for l in labels_present},
        "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred": confusion_matrix(y_true, y_pred, labels=LABELS).tolist()},
    }
    if with_ci:
        out["macro_f1_ci95"] = bootstrap_ci(y_true, y_pred)
    return out


def plot_confusion(rep: dict, path: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array(rep["confusion_matrix"]["rows_true_cols_pred"], dtype=float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
