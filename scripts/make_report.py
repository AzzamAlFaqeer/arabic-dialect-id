"""Build results/RESULTS.md from the JSON outputs, so README numbers are never typed by hand."""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "results"
b = json.load(open(R / "baselines.json"))
L = []
a = json.load(open(R / "data_audit.json"))
L += ["### Data after cleaning", "", "| split | raw | clean | removed: length | removed: duplicates | removed: overlap with train |", "|---|---|---|---|---|---|"]
for s in ("train", "dev", "test"):
    x = a[s]; L.append(f"| {s} | {x['rows_raw']} | {x['rows_clean']} | {x['dropped_length']} | {x['dropped_within_split_duplicates']} | {x['dropped_overlap_with_train']} |")
L += ["", "### Main results (macro-F1, test split; 95% bootstrap CI over sentences)", "",
      "| model | dev macro-F1 | test macro-F1 | 95% CI | test accuracy | external macro-F1 | external accuracy |", "|---|---|---|---|---|---|---|"]
rows = [(n, v) for n, v in b.items()]
t = R / "transformer.json"
if t.exists():
    tj = json.load(open(t)); rows.append(("camelbert_da_top2 (partial FT)", {"dev_macro_f1": tj["dev_macro_f1"], "test": tj["test"], "external_arsarcasm": tj["external_arsarcasm"]}))
for n, v in rows:
    ci = v["test"]["macro_f1_ci95"]
    L.append(f"| {n} | {v['dev_macro_f1']:.3f} | {v['test']['macro_f1']:.3f} | {ci[0]:.3f} to {ci[1]:.3f} | {v['test']['accuracy']:.3f} | {v['external_arsarcasm']['macro_f1']:.3f} | {v['external_arsarcasm']['accuracy']:.3f} |")
fin = json.load(open(R / "final_classical.json"))["final"]
L += ["", f"### Per-class results of the dev-selected classical model (`{fin}`), test split", "", "| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
for k, x in b[fin]["test"]["per_class"].items():
    L.append(f"| {k} | {x['precision']:.2f} | {x['recall']:.2f} | {x['f1-score']:.2f} | {int(x['support'])} |")
if t.exists():
    L += ["", "### Per-class results, transformer, test split", "", "| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
    for k, x in tj["test"]["per_class"].items():
        L.append(f"| {k} | {x['precision']:.2f} | {x['recall']:.2f} | {x['f1-score']:.2f} | {int(x['support'])} |")
ab = json.load(open(R / "ablation_normalisation.json"))
L += ["", f"### Normalisation ablation (`{fin}`)", "", "| normalisation | test macro-F1 | external macro-F1 |", "|---|---|---|"]
for k, x in ab.items(): L.append(f"| {k} | {x['test_macro_f1']:.3f} | {x['external_macro_f1']:.3f} |")
sc = R / "shortcut_ablation.json"
if sc.exists():
    s = json.load(open(sc))
    L += ["", "### Shortcut ablation (cue removed from train and test, model retrained)", "", "| variant | test macro-F1 | 95% CI | F1 per class | cue removed at test time only |", "|---|---|---|---|---|"]
    for k, x in s.items():
        L.append(f"| {k} | {x['retrained_macro_f1']:.3f} | {x['retrained_ci95'][0]:.3f} to {x['retrained_ci95'][1]:.3f} | {x['per_class_f1']} | {x['test_only_removal_macro_f1']:.3f} |")
(R / "RESULTS.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
