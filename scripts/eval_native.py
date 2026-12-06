"""Score a native-speaker CSV (columns: text, dialect[, variety, topic]).

Yemeni (YEM) is not one of the model's training classes, so for YEM rows we report WHERE the
predictions land, not an accuracy. For GLF and EGY rows we report recall.

    python scripts/eval_native.py data/native_eval/native_eval.csv [--model classical]
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialectid import predict as P

ap = argparse.ArgumentParser(); ap.add_argument("csv"); a = ap.parse_args()
df = pd.read_csv(a.csv).dropna(subset=["text", "dialect"])
pipe = P.load()
df["pred"] = [P.predict(pipe, t)["label"] for t in df.text]
out = {}
for d, g in df.groupby("dialect"):
    c = Counter(g.pred)
    out[d] = {"n": len(g), "predicted_as": {k: round(v / len(g), 3) for k, v in c.most_common()}}
    if d in ("GLF", "EGY"):
        out[d]["recall"] = round(float((g.pred == d).mean()), 3)
print(json.dumps(out, indent=1))
json.dump(out, open(Path(__file__).resolve().parents[1] / "results" / "native_eval.json", "w"), indent=1)
