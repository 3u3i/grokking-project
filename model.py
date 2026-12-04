import math

import torch
from torch import nn


class OneLayerTransformer(nn.Module):
    def __init__(self, p=113, d_model=128, n_heads=4, d_mlp=512, n_ctx=3):
        super().__init__()
        self.d_head = d_model // n_heads
        vocab = p + 1  # include "="

        def rand(*shape, scale=1 / math.sqrt(d_model)):
            return nn.Parameter(torch.randn(*shape) * scale)

        # embeddings
        self.embed = rand(vocab, d_model)
        self.pos_embed = rand(n_ctx, d_model)

        # attention
        self.W_Q = rand(n_heads, d_model, self.d_head)
        self.W_K = rand(n_heads, d_model, self.d_head)
        self.W_V = rand(n_heads, d_model, self.d_head)
        self.W_O = rand(n_heads, self.d_head, d_model)

        # mlp
        self.W_in = rand(d_model, d_mlp)
        self.b_in = nn.Parameter(torch.zeros(d_mlp))
        self.W_out = rand(d_mlp, d_model)
        self.b_out = nn.Parameter(torch.zeros(d_model))

        self.unembed = rand(d_model, p, scale=1 / math.sqrt(p))

        mask = torch.tril(torch.ones(n_ctx, n_ctx, dtype=torch.bool))
        self.register_buffer("causal_mask", mask)

    def forward(self, tokens):
        x = self.embed[tokens] + self.pos_embed

        # attention
        q = torch.einsum("bsd,hde->bhse", x, self.W_Q)
        k = torch.einsum("bsd,hde->bhse", x, self.W_K)
        v = torch.einsum("bsd,hde->bhse", x, self.W_V)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~self.causal_mask, float("-inf"))
        pattern = scores.softmax(dim=-1)
        z = pattern @ v
        x = x + torch.einsum("bhse,hed->bsd", z, self.W_O)

        # mlp
        hidden = torch.relu(x @ self.W_in + self.b_in)
        x = x + hidden @ self.W_out + self.b_out

        return x[:, -1] @ self.unembed  # "=" position
