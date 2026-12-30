"""The same GPT as models/torch_gpt.py, written in MLX."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from cudaintosh.config import GPTConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig, sdpa: bool = False):
        super().__init__()
        self.n_head = cfg.n_head
        self.sdpa = sdpa
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        B, T, C = x.shape
        hd = C // self.n_head
        q, k, v = mx.split(self.qkv(x), 3, axis=2)
        q = q.reshape(B, T, self.n_head, hd).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.n_head, hd).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.n_head, hd).transpose(0, 2, 1, 3)
        scale = 1.0 / math.sqrt(hd)
        if self.sdpa:
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        else:
            att = (q @ k.transpose(0, 1, 3, 2)) * scale
            att = mx.where(mask, att, -mx.inf)
            att = mx.softmax(att, axis=-1)
            y = att @ v
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, sdpa: bool = False):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg, sdpa)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.fc_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        x = x + self.attn(self.ln1(x), mask)
        return x + self.fc_proj(nn.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig, sdpa: bool = False):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = [Block(cfg, sdpa) for _ in range(cfg.n_layer)]
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size)
        self._init()

    def _init(self) -> None:
        # Same scheme as the PyTorch model: N(0, 0.02) weights, zero biases, LayerNorm at (1, 0).
        def init(path: str, p: mx.array) -> mx.array:
            if ".ln" in "." + path:  # ln1, ln2, ln_f keep their defaults
                return p
            if path.endswith("weight"):
                return mx.random.normal(p.shape, scale=0.02)
            return mx.zeros_like(p)

        from mlx.utils import tree_flatten, tree_unflatten

        flat = [(k, init(k, v)) for k, v in tree_flatten(self.parameters())]
        self.update(tree_unflatten(flat))

    def __call__(self, idx: mx.array) -> mx.array:
        B, T = idx.shape
        mask = mx.tril(mx.ones((T, T), dtype=mx.bool_))
        x = self.tok_emb(idx) + self.pos_emb(mx.arange(T))
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.ln_f(x))

    def loss(self, idx: mx.array, targets: mx.array) -> mx.array:
        logits = self(idx)
        return nn.losses.cross_entropy(logits, targets, reduction="mean")

    def num_params(self) -> int:
        from mlx.utils import tree_flatten

        return sum(v.size for _, v in tree_flatten(self.parameters()))
