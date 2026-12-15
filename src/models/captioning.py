from __future__ import annotations

import torch
import torch.nn as nn

from src.data.captioning import BOS, EOS, MAX_LEN, PAD


class CaptionDecoder(nn.Module):
    """Transformer decoder: each word attends to the earlier words and to the image regions."""

    def __init__(self, feature_dim: int, vocab_size: int, d_model: int = 256, heads: int = 4, layers: int = 3,
                 regions: int = 49, max_len: int = MAX_LEN, dropout: float = 0.1):
        super().__init__()
        self.image_proj = nn.Linear(feature_dim, d_model)
        self.region_pos = nn.Parameter(torch.zeros(1, regions, d_model))
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.word_pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        layer = nn.TransformerDecoderLayer(d_model, heads, 4 * d_model, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.out = nn.Linear(d_model, vocab_size)
        self.max_len = max_len

    def forward(self, features: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """features: (B, regions, feature_dim); tokens: (B, T) -> next-word scores (B, T, vocab)."""
        memory = self.image_proj(features) + self.region_pos[:, : features.shape[1]]
        x = self.embed(tokens) + self.word_pos[:, : tokens.shape[1]]
        T = tokens.shape[1]
        causal = torch.ones(T, T, dtype=torch.bool, device=tokens.device).triu(1)
        x = self.decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=tokens == PAD, tgt_is_causal=True)
        return self.out(x)

    @torch.no_grad()
    def generate(self, features: torch.Tensor) -> torch.Tensor:
        """Greedy decoding: start at <bos>, add the most likely word until <eos> or max_len."""
        tokens = torch.full((features.shape[0], 1), BOS, dtype=torch.long, device=features.device)
        done = torch.zeros(features.shape[0], dtype=torch.bool, device=features.device)
        for _ in range(self.max_len - 1):
            nxt = self.forward(features, tokens)[:, -1].argmax(-1)
            nxt = nxt.masked_fill(done, PAD)
            tokens = torch.cat([tokens, nxt[:, None]], dim=1)
            done |= nxt == EOS
            if done.all():
                break
        return tokens
