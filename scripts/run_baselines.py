"""Reproduce every number in README.md for the classical models.

    python scripts/run_baselines.py

Protocol: hyper-parameters are chosen on dev only; the test set and the external
set are scored once per final configuration.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialectid import models
from dialectid.data import clean_elhaj, load_arsarcasm_external, save_splits
from dialectid.evaluate import full_report, macro_f1, plot_confusion

R = Path(__file__).resolve().parents[1] / "results"
R.mkdir(exist_ok=True)
(R / "figures").mkdir(exist_ok=True)

cleaned, audit = clean_elhaj()
json.dump(audit, open(R / "data_audit.json", "w"), indent=1, ensure_ascii=False)
save_splits(cleaned, Path(__file__).resolve().parents[1] / "data" / "processed")
tr, dv, te = cleaned["train"], cleaned["dev"], cleaned["test"]
ext = load_arsarcasm_external()
print("sizes", len(tr), len(dv), len(te), "external", len(ext), flush=True)

summary, dev_log = {}, []
best = {}
for name in models.MODEL_NAMES:
    t0 = time.time()
    scores = []
    for C in models.GRIDS[name]:
        m = models.build(name, C=C).fit(tr.text, tr.label)
        scores.append((macro_f1(dv.label, m.predict(dv.text)), C))
        dev_log.append({"model": name, "C": C, "dev_macro_f1": scores[-1][0]})
    dev_f1, C = max(scores)
    m = models.build(name, C=C).fit(tr.text, tr.label)
    rep_te = full_report(te.label, m.predict(te.text))
    rep_ex = full_report(ext.label, m.predict(ext.text))
    summary[name] = {"C": C, "dev_macro_f1": dev_f1, "test": rep_te, "external_arsarcasm": rep_ex,
                     "seconds": round(time.time() - t0, 1)}
    best[name] = m
    print(f"{name:14s} C={C:<5} dev={dev_f1:.3f} test={rep_te['macro_f1']:.3f} "
          f"ci={tuple(round(x,3) for x in rep_te['macro_f1_ci95'])} ext={rep_ex['macro_f1']:.3f}", flush=True)

json.dump(summary, open(R / "baselines.json", "w"), indent=1)
pd.DataFrame(dev_log).to_csv(R / "dev_grid.csv", index=False)

# pick the final classical model by DEV macro-F1 only
final = max((n for n in summary if n != "majority"), key=lambda n: summary[n]["dev_macro_f1"])
print("final classical model (chosen on dev):", final)
joblib.dump(best[final], Path(__file__).resolve().parents[1] / "models" / "classical.joblib", compress=3)
json.dump({"final": final, **{k: summary[final][k] for k in ("C", "dev_macro_f1")}}, open(R / "final_classical.json", "w"))
plot_confusion(summary[final]["test"], str(R / "figures" / "cm_test_classical.png"), f"{final}: El-Haj test")
plot_confusion(summary[final]["external_arsarcasm"], str(R / "figures" / "cm_external_classical.png"), f"{final}: ArSarcasm (external)")

# normalisation ablation with the final model family and its dev-chosen C
abl = {}
for lvl in ("none", "light", "heavy"):
    m = models.build(final, C=summary[final]["C"], norm=lvl).fit(tr.text, tr.label)
    abl[lvl] = {"test_macro_f1": macro_f1(te.label, m.predict(te.text)),
                "external_macro_f1": macro_f1(ext.label, m.predict(ext.text))}
    print("norm", lvl, abl[lvl], flush=True)
json.dump(abl, open(R / "ablation_normalisation.json", "w"), indent=1)

# error analysis file
m = best[final]
te2 = te.copy(); te2["pred"] = m.predict(te.text)
te2[te2.label != te2.pred].to_csv(R / "errors_test_classical.csv", index=False)
