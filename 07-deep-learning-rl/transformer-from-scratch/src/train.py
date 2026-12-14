#!/usr/bin/env python3
"""Train a tiny decoder-only Transformer on Tiny Shakespeare, CPU only."""
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/train.json").read_text())
OUT = ROOT / "runs" / os.environ.get("RUN_ID", "transformer-cpu-01")
if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite {OUT}")
OUT.mkdir(parents=True)
(OUT / "metrics.jsonl").touch()
seed = CONFIG["seed"]
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(8)

text = (ROOT / "data/input.txt").read_text(encoding="utf-8")
vocab = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for ch, i in stoi.items()}
tokens = torch.tensor([stoi[c] for c in text], dtype=torch.long)
split = int(0.9 * len(tokens))
train_data, val_data = tokens[:split], tokens[split:]

class CausalSelfAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.last_attention = None

    def forward(self, x, save_attention=False):
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.tril(torch.ones(t, t, device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal_mask, float("-inf"))
        weights = scores.softmax(dim=-1)
        if save_attention:
            self.last_attention = weights[0].detach().cpu()
        y = self.dropout(weights) @ v
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(y)

class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, heads, dropout)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim), nn.Dropout(dropout))

    def forward(self, x, save_attention=False):
        x = x + self.attn(self.ln1(x), save_attention=save_attention)
        return x + self.mlp(self.ln2(x))

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        c, d, h, n = len(vocab), CONFIG["embedding_dim"], CONFIG["heads"], CONFIG["layers"]
        self.token = nn.Embedding(c, d)
        self.position = nn.Embedding(CONFIG["block_size"], d)
        self.blocks = nn.ModuleList([Block(d, h, CONFIG["dropout"]) for _ in range(n)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, c, bias=False)
        self.head.weight = self.token.weight

    def forward(self, idx, save_attention=False):
        _, t = idx.shape
        x = self.token(idx) + self.position(torch.arange(t, device=idx.device))
        for block in self.blocks:
            x = block(x, save_attention=save_attention)
        return self.head(self.ln(x))

    @torch.no_grad()
    def generate(self, idx, count):
        self.eval()
        for _ in range(count):
            logits = self(idx[:, -CONFIG["block_size"]:])[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat((idx, nxt), dim=1)
        return idx

model = TinyGPT().cpu()
optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"])

def batch(split_name):
    data = train_data if split_name == "train" else val_data
    ix = torch.randint(len(data) - CONFIG["block_size"] - 1, (CONFIG["batch_size"],))
    x = torch.stack([data[i:i + CONFIG["block_size"]] for i in ix])
    y = torch.stack([data[i + 1:i + CONFIG["block_size"] + 1] for i in ix])
    return x, y

@torch.no_grad()
def evaluate():
    model.eval()
    out = {}
    for name in ("train", "validation"):
        vals = []
        for _ in range(CONFIG["evaluation_batches"]):
            x, y = batch("train" if name == "train" else "validation")
            vals.append(F.cross_entropy(model(x).reshape(-1, len(vocab)), y.reshape(-1)).item())
        out[name] = float(np.mean(vals))
    model.train()
    return out

started = time.perf_counter()
model.train()
for step in range(1, CONFIG["steps"] + 1):
    x, y = batch("train")
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, len(vocab)), y.reshape(-1))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    if step == 1 or step % CONFIG["eval_interval"] == 0 or step == CONFIG["steps"]:
        measured = evaluate()
        row = {"step": step, "train_loss": measured["train"], "validation_loss": measured["validation"], "elapsed_s": time.perf_counter() - started}
        with (OUT / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

model.eval()
prompt = torch.tensor([[stoi["\n"]]], dtype=torch.long)
sample = model.generate(prompt, CONFIG["max_generated_characters"])[0].tolist()
(OUT / "generated.txt").write_text("".join(itos[i] for i in sample), encoding="utf-8")
model(tokens[split:split + CONFIG["block_size"]].unsqueeze(0), save_attention=True)
attn = model.blocks[-1].attn.last_attention.numpy()
np.save(OUT / "attention_heads.npy", attn)
np.savetxt(OUT / "attention_head_0.csv", attn[0], delimiter=",")
torch.save({"model": model.state_dict(), "vocabulary": vocab, "config": CONFIG}, OUT / "model.pt")
summary = {"seed": seed, "device": "cpu", "steps": CONFIG["steps"], "characters": len(text), "vocabulary_size": len(vocab), "parameters": sum(p.numel() for p in model.parameters()), "final": row, "wall_seconds": time.perf_counter() - started}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({"complete": True, **summary}), flush=True)
