# -*- coding: utf-8 -*-
"""情 · 359M 短对话模型 v0.1（研究预览）自包含推理脚本。

输入格式沿用训练时的格式（不是自然聊天 API）：
    <emo:neutral><int:0.7> 人：<你的话>｜情：<emo:neutral><int:0.7>
输出短回复；它不是通用聊天模型，不能多轮自主对话。
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import torch
from tokenizers import Tokenizer
from emo160.config import ModelConfig
from emo160.model import EmoGPT

HERE = Path(__file__).resolve().parent
EMO = ["joy", "calm", "anticipation", "anxious", "compassion", "neutral"]

def cond_ids(tok, emo, intensity):
    if emo not in EMO:
        raise ValueError(f"emo must be one of {EMO}")
    return [tok.token_to_id(f"<emo:{emo}>"), tok.token_to_id(f"<int:{intensity:.1f}>")]

def context_ids(tok, emo, context_text, intensity=0.7, repeat_cond=True):
    ctx = tok.encode(context_text, add_special_tokens=False).ids
    h = cond_ids(tok, emo, intensity)
    return h + ctx + (h if repeat_cond else [])

@torch.no_grad()
def generate(model, ids, n_new=64, temp=0.7, top_p=0.9, seed=0, device="cpu", eos_id=None):
    torch.manual_seed(seed)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = []
    for _ in range(n_new):
        logits, _ = model(x)
        lg = logits[0, -1].float() / max(1e-5, temp)
        v, idx = torch.sort(lg, descending=True)
        probs = torch.softmax(v, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        k = int((cum <= top_p).sum().item()) + 1
        probs = probs[:k] / probs[:k].sum()
        nxt = int(idx[int(torch.multinomial(probs, 1).item())])
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        if eos_id is not None and nxt == eos_id:
            break
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="今天天气真好")
    ap.add_argument("--emotion", default="neutral", choices=EMO)
    ap.add_argument("--intensity", type=float, default=0.7)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--weights", default=str(HERE / "mt_v3_release.pt"))
    args = ap.parse_args()
    tok = Tokenizer.from_file(str(HERE / "tokenizer" / "bpe32k.json"))
    cfg = ModelConfig(**json.loads((HERE / "configs" / "model_config.json").read_text(encoding="utf-8")))
    model = EmoGPT(cfg).to(args.device)
    payload = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    ctx = "人：" + args.prompt + "｜情："
    ids = context_ids(tok, args.emotion, ctx, args.intensity)
    eos = tok.token_to_id("<eos>")
    out = generate(model, ids, args.max_new, seed=args.seed, device=args.device, eos_id=eos)
    print(tok.decode(out, skip_special_tokens=True).strip())

if __name__ == "__main__":
    main()
