"""Partial fine-tuning of CAMeLBERT-DA (Apache-2.0) on CPU.

Only the top `n_train_layers` encoder layers and the classifier head are trained;
lower layers run under no_grad. This is a deliberate compromise for free, CPU-only
hardware (2 cores, <2 GB RAM). It is NOT full fine-tuning and is reported as such.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from . import LABELS
from .text import normalize

MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-da"


class Clf(nn.Module):
    def __init__(self, n_train_layers: int = 2, model_name: str = MODEL):
        super().__init__()
        from transformers import AutoModel

        self.bert = AutoModel.from_pretrained(model_name, attn_implementation="eager")
        for p in self.bert.parameters():
            p.requires_grad = False
        layers = self.bert.encoder.layer
        for l in layers[len(layers) - n_train_layers:]:
            for p in l.parameters():
                p.requires_grad = True
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(self.bert.config.hidden_size, len(LABELS))
        self.n_frozen = len(layers) - n_train_layers

    def forward(self, ids, mask):
        emb = self.bert.embeddings(input_ids=ids)
        ext = (1.0 - mask[:, None, None, :].float()) * -1e9
        h = emb
        with torch.no_grad():
            for l in self.bert.encoder.layer[: self.n_frozen]:
                h = l(h, attention_mask=ext)
                h = h[0] if isinstance(h, tuple) else h
        for l in self.bert.encoder.layer[self.n_frozen:]:
            h = l(h, attention_mask=ext)
            h = h[0] if isinstance(h, tuple) else h
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(self.drop(pooled))


def encode(tok, texts, max_len):
    return tok([normalize(t, "light") for t in texts], truncation=True, max_length=max_len,
               padding=True, return_tensors="pt")


def predict_proba(model, tok, texts, max_len=64, bs=64):
    model.eval()
    out = []
    order = np.argsort([len(t) for t in texts])
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            b = encode(tok, [texts[j] for j in idx], max_len)
            out.append((idx, torch.softmax(model(b["input_ids"], b["attention_mask"]), -1).numpy()))
    probs = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
    for idx, p in out:
        probs[idx] = p
    return probs


def fit(train_texts, train_labels, dev_texts, dev_labels, epochs=2, bs=16, lr=5e-5, max_len=64,
        n_train_layers=2, seed=0, log=print):
    from transformers import AutoTokenizer

    from .evaluate import macro_f1

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = Clf(n_train_layers)
    y = np.array([LABELS.index(l) for l in train_labels])
    counts = np.bincount(y, minlength=len(LABELS))
    w = torch.tensor(len(y) / (len(LABELS) * np.maximum(counts, 1)), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = epochs * ((len(y) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, (steps - s) / steps))
    best, best_state, step, t0 = -1, None, 0, time.time()
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(y))
        for i in range(0, len(y), bs):
            idx = perm[i:i + bs]
            b = encode(tok, [train_texts[j] for j in idx], max_len)
            loss = lossf(model(b["input_ids"], b["attention_mask"]), torch.tensor(y[idx]))
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 50 == 0:
                log(f"ep{ep} step {step}/{steps} loss {loss.item():.3f} {time.time()-t0:.0f}s")
        pdv = predict_proba(model, tok, list(dev_texts), max_len)
        f1 = macro_f1(list(dev_labels), [LABELS[k] for k in pdv.argmax(1)])
        log(f"epoch {ep} dev macro-F1 {f1:.4f}")
        if f1 > best:
            best = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items() if "head" in k or any(f"layer.{j}." in k for j in range(model.n_frozen, 12))}
    model.load_state_dict(best_state, strict=False)
    return model, tok, best
