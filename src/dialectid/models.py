"""Classical, fully inspectable classifiers. Each factory returns an sklearn Pipeline."""
from __future__ import annotations

from functools import partial

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .text import normalize


def _word(**kw):
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           token_pattern=r"(?u)\b\w+\b", **kw)


def _char(**kw):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), min_df=2, sublinear_tf=True,
                           max_features=300_000, **kw)


def build(name: str, C: float = 1.0, norm: str = "light") -> Pipeline:
    prep = partial(normalize, level=norm)
    if name == "majority":
        feats, clf = _word(preprocessor=prep), DummyClassifier(strategy="most_frequent")
    elif name == "word_lr":
        feats, clf = _word(preprocessor=prep), LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    elif name == "char_svm":
        feats, clf = _char(preprocessor=prep), LinearSVC(C=C, class_weight="balanced")
    elif name == "char_lr":
        feats, clf = _char(preprocessor=prep), LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    elif name == "char_nb":
        feats, clf = _char(preprocessor=prep), ComplementNB(alpha=C)
    elif name == "wordchar_svm":
        feats = FeatureUnion([("w", _word(preprocessor=prep)), ("c", _char(preprocessor=prep))])
        clf = LinearSVC(C=C, class_weight="balanced")
    elif name == "wordchar_lr":
        feats = FeatureUnion([("w", _word(preprocessor=prep)), ("c", _char(preprocessor=prep))])
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    else:
        raise ValueError(f"unknown model {name!r}")
    return Pipeline([("features", feats), ("clf", clf)])


MODEL_NAMES = ["majority", "word_lr", "char_nb", "char_svm", "char_lr", "wordchar_svm", "wordchar_lr"]
GRIDS = {
    "word_lr": [1, 3, 10, 30],
    "char_nb": [0.1, 0.3, 1.0],
    "char_svm": [0.1, 0.3, 1.0],
    "char_lr": [3, 10, 30],
    "wordchar_svm": [0.1, 0.3, 1.0],
    "wordchar_lr": [3, 10, 30],
    "majority": [1],
}
