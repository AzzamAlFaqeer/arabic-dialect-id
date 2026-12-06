"""Partial fine-tune CAMeLBERT-DA, then score test + external once. Results -> results/transformer.json"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialectid import LABELS
from dialectid.data import clean_elhaj, load_arsarcasm_external
from dialectid.evaluate import full_report, plot_confusion
from dialectid import transformer as T
R = Path(__file__).resolve().parents[1] / "results"
cleaned, _ = clean_elhaj()
tr, dv, te = cleaned["train"], cleaned["dev"], cleaned["test"]
ext = load_arsarcasm_external()
t0 = time.time()
model, tok, dev_f1 = T.fit(list(tr.text), list(tr.label), list(dv.text), list(dv.label),
                           epochs=int(sys.argv[1]) if len(sys.argv) > 1 else 2,
                           log=lambda s: print(s, flush=True))
out = {"model": T.MODEL, "trained": "top 2 encoder layers + head (partial fine-tuning, CPU)", "dev_macro_f1": dev_f1,
       "train_seconds": round(time.time() - t0)}
for name, df in (("test", te), ("external_arsarcasm", ext)):
    p = T.predict_proba(model, tok, list(df.text))
    pred = [LABELS[k] for k in p.argmax(1)]
    out[name] = full_report(list(df.label), pred)
    np.save(R / f"transformer_probs_{name}.npy", p)
    if name == "test":
        d = df.copy(); d["pred"] = pred; d[d.label != d.pred].to_csv(R / "errors_test_transformer.csv", index=False)
    print(name, out[name]["macro_f1"], out[name]["macro_f1_ci95"], flush=True)
plot_confusion(out["test"], str(R / "figures" / "cm_test_transformer.png"), "CAMeLBERT-DA (partial FT): El-Haj test")
plot_confusion(out["external_arsarcasm"], str(R / "figures" / "cm_external_transformer.png"), "CAMeLBERT-DA (partial FT): ArSarcasm")
json.dump(out, open(R / "transformer.json", "w"), indent=1)
import torch; torch.save({k: v for k, v in model.state_dict().items() if "head" in k or "layer.10." in k or "layer.11." in k}, R.parent / "models" / "camelbert_top2.pt")
