"""Descriptive analysis used in the README: length by class, top features, error structure."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialectid import predict as P, LABELS
root = Path(__file__).resolve().parents[1]
tr = pd.read_csv(root / "data/processed/train.csv"); te = pd.read_csv(root / "data/processed/test.csv")
out = {"train_chars_by_class": tr.assign(n=tr.text.str.len()).groupby("label").n.describe()[["mean", "50%"]].round(1).reindex(LABELS).to_dict("index")}
pipe = P.load()
names = np.array(pipe.named_steps["features"].get_feature_names_out()); clf = pipe.named_steps["clf"]
out["top_features"] = {c: [n.strip() for n in names[np.argsort(-clf.coef_[i])[:15]]] for i, c in enumerate(clf.classes_)}
te["pred"] = pipe.predict(te.text)
te["words"] = te.text.str.split().str.len()
te["bucket"] = pd.cut(te.words, [0, 4, 9, 19, 10000], labels=["1-4", "5-9", "10-19", "20+"])
out["accuracy_by_length"] = te.assign(ok=te.label == te.pred).groupby("bucket", observed=True).ok.agg(["mean", "size"]).round(3).to_dict("index")
json.dump(out, open(root / "results/analysis.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
