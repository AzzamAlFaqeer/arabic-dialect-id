"""Does the model lean on shortcuts (punctuation habits, country names) instead of dialect?

Re-trains the dev-selected classical model with the cue removed from BOTH train and test,
and, separately, removes the cue from test only (a 'what if the cue is absent at deployment' check).
"""
import json, sys
from functools import partial
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialectid import models
from dialectid.evaluate import macro_f1, full_report
from dialectid.text import normalize, strip_punct, mask_places
root = Path(__file__).resolve().parents[1]
tr = pd.read_csv(root / "data/processed/train.csv"); te = pd.read_csv(root / "data/processed/test.csv")
cfg = json.load(open(root / "results/final_classical.json"))
name, C = cfg["final"], cfg["C"]
variants = {"baseline (light)": lambda s: s, "no punctuation": strip_punct, "places masked": mask_places,
            "no punctuation + places masked": lambda s: strip_punct(mask_places(s))}
res = {}
base = models.build(name, C=C).fit(tr.text, tr.label)
for v, f in variants.items():
    trf, tef = tr.text.map(f), te.text.map(f)
    retr = models.build(name, C=C).fit(trf, tr.label)
    r_re = full_report(list(te.label), list(retr.predict(tef)))
    res[v] = {"retrained_macro_f1": r_re["macro_f1"], "retrained_ci95": r_re["macro_f1_ci95"],
              "per_class_f1": {k: round(x["f1-score"], 3) for k, x in r_re["per_class"].items()},
              "test_only_removal_macro_f1": macro_f1(list(te.label), list(base.predict(tef)))}
    print(v, round(res[v]["retrained_macro_f1"], 3), res[v]["per_class_f1"], "test-only:", round(res[v]["test_only_removal_macro_f1"], 3), flush=True)
json.dump(res, open(root / "results/shortcut_ablation.json", "w"), indent=1)
