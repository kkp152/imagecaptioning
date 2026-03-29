"""
Neural Image Caption (NIC) — CNN encoder + RNN decoder (teacher forcing during training).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .decoder import CaptionDecoder
from .encoder import CNNEncoder


class NICCaptioner(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        backbone: str = "resnet152",
        embed_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 1,
        cell: str = "lstm",
        dropout: float = 0.0,
        pad_idx: int = 0,
        pretrained_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = CNNEncoder(
            backbone=backbone, embed_dim=embed_dim, pretrained=pretrained_encoder
        )
        self.decoder = CaptionDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            cell=cell,
            dropout=dropout,
            pad_idx=pad_idx,
        )

    def forward(self, images: torch.Tensor, captions_in: torch.Tensor):
        img_emb = self.encoder(images)
        if self.decoder.cell_type == "lstm":
            h0, c0 = self.decoder.init_hidden_from_image(img_emb)
            hidden = (h0, c0)
        else:
            hidden = self.decoder.init_hidden_from_image(img_emb)
        logits, _ = self.decoder(captions_in, hidden)
        return logits
