"""Train a small character-level decoder-only Transformer from random initialization."""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.n_head = n_head
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.register_buffer("causal_mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x, return_attention=False):
        batch, steps, channels = x.shape
        head_dim = channels // self.n_head
        k = self.key(x).view(batch, steps, self.n_head, head_dim).transpose(1, 2)
        q = self.query(x).view(batch, steps, self.n_head, head_dim).transpose(1, 2)
        v = self.value(x).view(batch, steps, self.n_head, head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * (head_dim ** -0.5)
        scores = scores.masked_fill(self.causal_mask[:steps, :steps] == 0, float("-inf"))
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(batch, steps, channels)
        out = self.resid_dropout(self.proj(out))
        return (out, weights) if return_attention else out


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
                                 nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ff = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ff(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd=96, n_head=4, n_layer=3, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.final_ln = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, need_attention=False):
        _, steps = idx.shape
        positions = torch.arange(steps, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)[None, :, :]
        attn = None
        for i, block in enumerate(self.blocks):
            if need_attention and i == len(self.blocks) - 1:
                attended, attn = block.attn(block.ln1(x), return_attention=True)
                x = x + attended
                x = x + block.ff(block.ln2(x))
            else:
                x = block(x)
        logits = self.lm_head(self.final_ln(x))
        loss = None if targets is None else F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, attn

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            context = idx[:, -self.block_size:]
            logits = self(context)[0][:, -1, :] / temperature
            if top_k is not None:
                cutoff = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                logits[logits < cutoff] = -float("inf")
            idx_next = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.config.read_text())
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    text = args.data.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    ids = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    n = len(ids)
    n_train, n_val = int(n * cfg["split"]["train"]), int(n * cfg["split"]["validation"])
    splits = {"train": ids[:n_train], "validation": ids[n_train:n_train+n_val], "test": ids[n_train+n_val:]}
    (args.output / "tokenizer.json").write_text(json.dumps({"type":"character-level","stoi":stoi,"itos":itos},ensure_ascii=False,indent=2)+"\n")
    (args.output / "dataset.json").write_text(json.dumps({"dataset":"Tiny Shakespeare","characters":n,"vocabulary_size":len(chars),"split_sizes":{k:len(v) for k,v in splits.items()},"split_policy":"ordered contiguous 80/10/10; no shuffling before split"},indent=2)+"\n")
    mcfg = cfg["model"]
    model = TinyGPT(len(chars), **mcfg)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["optimization"]["learning_rate"], weight_decay=cfg["optimization"]["weight_decay"])
    block, batch = mcfg["block_size"], cfg["optimization"]["batch_size"]
    def get_batch(split):
        source = splits[split]
        starts = torch.randint(len(source)-block-1, (batch,))
        x = torch.stack([source[i:i+block] for i in starts])
        y = torch.stack([source[i+1:i+block+1] for i in starts])
        return x, y
    @torch.no_grad()
    def estimate(split):
        model.eval(); losses=[]
        for _ in range(cfg["optimization"]["eval_batches"]):
            x,y=get_batch(split); _,loss,_=model(x,y); losses.append(loss.item())
        model.train(); return float(np.mean(losses))
    with (args.output / "training.csv").open("x", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["step","train_loss","validation_loss","test_loss","elapsed_seconds"]);writer.writeheader()
        start=time.perf_counter(); init_train=estimate("train");init_val=estimate("validation");init_test=estimate("test")
        writer.writerow({"step":0,"train_loss":init_train,"validation_loss":init_val,"test_loss":init_test,"elapsed_seconds":0.0});f.flush()
        prompt=torch.tensor([[stoi["\n"]]],dtype=torch.long)
        with torch.no_grad():
            generated=model.generate(prompt,cfg["generation"]["max_new_tokens"],cfg["generation"]["temperature"],cfg["generation"]["top_k"])[0].tolist()
        samples=[{"step":0,"text":"".join(itos[i] for i in generated)}]
        for step in range(1,cfg["optimization"]["max_steps"]+1):
            x,y=get_batch("train"); logits,loss,_=model(x,y); optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            if step % cfg["optimization"]["eval_interval"]==0 or step==cfg["optimization"]["max_steps"]:
                row={"step":step,"train_loss":estimate("train"),"validation_loss":estimate("validation"),"test_loss":estimate("test"),"elapsed_seconds":time.perf_counter()-start}
                writer.writerow(row);f.flush()
                prompt=torch.tensor([[stoi["\n"]]],dtype=torch.long)
                with torch.no_grad():
                    generated=model.generate(prompt,cfg["generation"]["max_new_tokens"],cfg["generation"]["temperature"],cfg["generation"]["top_k"])[0].tolist()
                samples.append({"step":step,"text":"".join(itos[i] for i in generated)})
                print(json.dumps({"event":"evaluation","seed":cfg["seed"],**row}),flush=True)
        model.eval()
        torch.save({"model":model.state_dict(),"model_config":mcfg,"vocab_size":len(chars),"seed":cfg["seed"]},args.output/"model.pt")
        with torch.no_grad():
            ids_test=splits["test"]
            chunks=[]
            for start_i in range(0,len(ids_test)-block,block):
                chunks.append(model(ids_test[start_i:start_i+block][None,:],ids_test[start_i+1:start_i+block+1][None,:])[1].item())
            final_test=float(np.mean(chunks))
        final_test_estimate=estimate("test")
        model.eval()
        with torch.no_grad():
            prompt=torch.tensor([[stoi["\n"]]],dtype=torch.long)
            generated=model.generate(prompt,cfg["generation"]["max_new_tokens"],cfg["generation"]["temperature"],cfg["generation"]["top_k"])[0].tolist()
        samples.append({"step":"final-test-checkpoint","text":"".join(itos[i] for i in generated)})
        (args.output/"generations.json").write_text(json.dumps(samples,ensure_ascii=False,indent=2)+"\n")
        model.eval(); _,_,attn=model(torch.tensor([[stoi[c] for c in "ROMEO:"[:block]]]),need_attention=True)
        if attn is not None: np.save(args.output/"attention-sample.npy",attn[0,0].detach().cpu().numpy())
        metrics={"training_steps":cfg["optimization"]["max_steps"],"seed":cfg["seed"],"device":"CPU","parameter_count":n_params,"vocabulary_size":len(chars),"characters":n,"train_characters":len(splits["train"]),"validation_characters":len(splits["validation"]),"test_characters":len(splits["test"]),"initial_train_loss":init_train,"initial_validation_loss":init_val,"initial_test_loss_estimate":init_test,"final_test_loss_estimate":final_test_estimate,"final_test_loss_chunk_mean":final_test,"final_test_bits_per_character":final_test/math.log(2),"seconds":time.perf_counter()-start,"torch_version":torch.__version__,"split":"ordered contiguous 80/10/10"}
        (args.output/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=="__main__":
    main()
