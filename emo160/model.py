"""decoder-only 小模型：GQA + RoPE + SwiGLU + RMSNorm + tied embedding。

设计约束（来自计划文档 §6，代码里按 config 驱动，不写死维度）：
- head_dim 固定 64（RoPE 频率维度一致，方便 160M → 245M 迁移）
- 有 LayerScale 残差缩放（扩容时新增层初始化为 1e-4，近似恒等映射）
- 无 bias、pre-norm、tied embedding
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def precompute_rope(head_dim: int, max_seq: int, base: float, device, dtype=torch.float32):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)                       # [S, hd/2]
    cos = torch.cos(freqs).to(dtype)                        # [S, hd/2]
    sin = torch.sin(freqs).to(dtype)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, hd]
    S = x.shape[-2]
    cos = cos[:S].view(1, 1, S, -1)
    sin = sin[:S].view(1, 1, S, -1)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.q_dim = cfg.n_heads * cfg.head_dim
        self.kv_dim = cfg.n_kv_heads * cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden, self.q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, cfg.hidden, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin):
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        # GQA：kv 头复制到 q 头数
        if self.n_heads != self.n_kv_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        drop = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop)
        y = y.transpose(1, 2).contiguous().view(B, S, self.q_dim)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate = nn.Linear(cfg.hidden, cfg.ffn, bias=False)
        self.up = nn.Linear(cfg.hidden, cfg.ffn, bias=False)
        self.down = nn.Linear(cfg.ffn, cfg.hidden, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layerscale_init: float = 1.0):
        super().__init__()
        self.norm1 = RMSNorm(cfg.hidden, cfg.rms_eps)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.hidden, cfg.rms_eps)
        self.mlp = SwiGLU(cfg)
        # 扩容时新增层用 1e-4：刚插入时残差分支≈0，近似恒等映射
        self.ls_attn = nn.Parameter(torch.full((cfg.hidden,), float(layerscale_init)))
        self.ls_mlp = nn.Parameter(torch.full((cfg.hidden,), float(layerscale_init)))

    def forward(self, x, cos, sin):
        x = x + self.ls_attn * self.attn(self.norm1(x), cos, sin)
        x = x + self.ls_mlp * self.mlp(self.norm2(x))
        return x


class CondInject(nn.Module):
    """把条件槽位的隐状态（可选：减掉六类均值后）加到正文位置。

    - 单层：cond_inject_at 生效（旧版）；多层：cond_inject_layers="2,3,4"（共用同一个 proj）。
    - 零初始化 → 训练开始时精确空操作；cond_inject_zero=True 时输入恒零（对照组）。
    - cond_inject_center=True 时减去 centers[i]（每层六类均值，来自初始化时的前向，非测试集）。
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.proj = nn.Linear(cfg.hidden, cfg.hidden, bias=False)
        nn.init.zeros_(self.proj.weight)
        self.scale = float(getattr(cfg, "cond_inject_scale", 1.0))
        self.zero = bool(getattr(cfg, "cond_inject_zero", False))
        self.center = bool(getattr(cfg, "cond_inject_center", False))
        layers = str(getattr(cfg, "cond_inject_layers", "") or "").strip()
        if layers:
            self.layers = [int(x) for x in layers.split(",") if x.strip()]
        else:
            at = int(getattr(cfg, "cond_inject_at", 0) or 0)
            self.layers = [at] if at else []
        self.register_buffer("centers", torch.zeros(max(1, len(self.layers)), cfg.hidden))

    def inject_after(self, h: torch.Tensor, block_no: int) -> torch.Tensor:
        """block_no 是刚跑完的 block 的 1-based 序号。"""
        if block_no not in self.layers or h.shape[1] <= 2:
            return h
        i = self.layers.index(block_no)
        c = h[:, :2].mean(dim=1)
        if self.zero:
            c = torch.zeros_like(c)
        elif self.center:
            c = c - self.centers[i].to(c.dtype)
        return torch.cat([h[:, :2], h[:, 2:] + self.scale * self.proj(c)[:, None, :]], dim=1)

    def forward(self, slot: torch.Tensor) -> torch.Tensor:      # 兼容旧调用
        c = slot.mean(dim=1)
        if self.zero:
            c = torch.zeros_like(c)
        return self.scale * self.proj(c)[:, None, :]


class EmoGPT(nn.Module):
    def __init__(self, cfg: ModelConfig, layerscale_init: float = 1.0):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden)
        self.blocks = nn.ModuleList([Block(cfg, layerscale_init) for _ in range(cfg.n_layers)])
        # 梯度检查点（用重算换显存）：只在训练且需要梯度时生效，
        # eval / 推理 / no_grad 下自动退化成普通前向。参数形状不变，旧 ckpt 照常加载。
        self.grad_ckpt = bool(getattr(cfg, "grad_ckpt", False))
        self.cond_inject = (CondInject(cfg)
                             if (getattr(cfg, "cond_inject_at", 0)
                                 or str(getattr(cfg, "cond_inject_layers", "") or "").strip())
                             else None)
        self.norm_f = RMSNorm(cfg.hidden, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.hidden, cfg.vocab_size, bias=False)
        if cfg.tied_embed:
            self.lm_head.weight = self.embed.weight
        cos, sin = precompute_rope(cfg.head_dim, cfg.max_seq, cfg.rope_base,
                                   device="cpu", dtype=torch.float32)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        if self.cond_inject is not None:
            nn.init.zeros_(self.cond_inject.proj.weight)   # 上面的 apply 会把它重新随机初始化，这里压回零
        # 残差输出投影按 1/sqrt(2L) 缩放（GPT-2 做法），深层更稳
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, mean=0.0, std=cfg.init_std / math.sqrt(2 * cfg.n_layers))

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=self.cfg.init_std)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=self.cfg.init_std)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                token_mask: torch.Tensor | None = None):
        B, S = idx.shape
        x = self.embed(idx)
        cos = self.rope_cos.to(x.device, x.dtype)
        sin = self.rope_sin.to(x.device, x.dtype)
        for i, blk in enumerate(self.blocks):
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                # use_reentrant=False：支持非张量参数、且不与 cond_inject 的 buffer 冲突
                x = torch.utils.checkpoint.checkpoint(blk, x, cos, sin, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
            if self.cond_inject is not None:
                x = self.cond_inject.inject_after(x, i + 1)
        x = self.norm_f(x)
        logits = self.lm_head(x)
        if targets is None:
            return logits, None
        # token_mask: 1=算损失（SFT 时只算助手回复），0=忽略
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)).float(),
            targets.view(-1),
            ignore_index=-100,
            reduction="none",
        )
        if token_mask is not None:
            loss = loss * token_mask.view(-1)
            denom = token_mask.sum().clamp_min(1)
            loss = loss.sum() / denom
        else:
            loss = loss.mean()
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=64, temperature=1.0, top_k=None,
                 top_p=None, repetition_penalty=1.0, eos_id=None):
        """采样生成。加 top_p 与 repetition_penalty：第一版出过"政治部主任、政治部主任"的复读。"""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float()
            # 重复惩罚：对已出现过的 token 降权
            if repetition_penalty and repetition_penalty > 1.0:
                for b in range(idx.size(0)):
                    seen = torch.unique(idx[b])
                    logits[b, seen] = logits[b, seen] / repetition_penalty
            logits = logits / max(1e-5, temperature)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            if top_p and 0 < top_p < 1.0:
                sl, si = torch.sort(logits, descending=True, dim=-1)
                cum = torch.cumsum(F.softmax(sl, dim=-1), dim=-1)
                mask = cum - F.softmax(sl, dim=-1) > top_p
                sl[mask] = -float("inf")
                logits = torch.full_like(logits, -float("inf")).scatter(1, si, sl)
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
            if eos_id is not None and int(nxt[0, 0]) == eos_id:
                break
        return idx
