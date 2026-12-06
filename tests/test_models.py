import pytest
from dialectid import models, LABELS

X = ["ازيك يا عم دلوقتي", "شلونك وشخبارك هالحين", "كيفك شو عم تعمل هلق", "واش راك بزاف مزيان", "إن هذا الأمر لا يمكن قبوله"] * 6
Y = ["EGY", "GLF", "LAV", "NOR", "MSA"] * 6

@pytest.mark.parametrize("name", models.MODEL_NAMES)
def test_fit_predict(name):
    m = models.build(name, C=1.0).fit(X, Y)
    pred = m.predict(X)
    assert set(pred) <= set(LABELS)

def test_unknown():
    with pytest.raises(ValueError):
        models.build("x")
