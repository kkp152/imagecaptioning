"""
RNN decoders (LSTM / GRU) conditioned on image embedding at the first time step (NIC-style).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CaptionDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        cell: str = "lstm",
        dropout: float = 0.0,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.cell_type = cell.lower()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pad_idx = pad_idx

        self.word_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.init_h = nn.Linear(embed_dim, hidden_dim)
        if self.cell_type == "lstm":
            self.init_c = nn.Linear(embed_dim, hidden_dim)
            self.rnn = nn.LSTM(
                embed_dim,
                hidden_dim,
                num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
        elif self.cell_type == "gru":
            self.rnn = nn.GRU(
                embed_dim,
                hidden_dim,
                num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
        else:
            raise ValueError("cell must be 'lstm' or 'gru'")

        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def init_hidden_from_image(
        self, image_embed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """
        image_embed: (B, embed_dim) — projects to RNN initial state(s).
        """
        h = torch.tanh(self.init_h(image_embed)).unsqueeze(0).expand(
            self.num_layers, -1, -1
        ).contiguous()
        if self.cell_type == "lstm":
            c = torch.tanh(self.init_c(image_embed)).unsqueeze(0).expand(
                self.num_layers, -1, -1
            ).contiguous()
            return h, c
        return h

    def forward(
        self,
        captions_in: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple | torch.Tensor]:
        emb = self.word_embed(captions_in)
        if self.cell_type == "lstm":
            out, hidden = self.rnn(emb, hidden)  # type: ignore[arg-type]
        else:
            out, hidden = self.rnn(emb, hidden)  # type: ignore[assignment]
        logits = self.fc_out(out)
        return logits, hidden
