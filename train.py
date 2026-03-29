#!/usr/bin/env python3
"""
Training entry point for NIC-style captioning (CNN encoder + LSTM/GRU decoder).

This script is a scaffold: full MS COCO training requires downloading annotations,
building a vocabulary, and multi-epoch optimization (see README).

Example (after implementing the data pipeline):

  python train.py --backbone resnet152 --cell lstm --coco-root ./data/coco
"""

from __future__ import annotations

import argparse

# Imports used once you wire COCO + DataLoader:
# import torch
# from torch.utils.data import DataLoader
# from src.models.nic_model import NICCaptioner


def main() -> None:
    p = argparse.ArgumentParser(description="Train NIC captioning on MS COCO")
    p.add_argument("--backbone", default="resnet152", choices=["vgg19", "resnet50", "resnet152"])
    p.add_argument("--cell", default="lstm", choices=["lstm", "gru"])
    p.add_argument("--embed-dim", type=int, default=512)
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--coco-root", type=str, default="./data/coco", help="Root with annotations/ and images/")
    args = p.parse_args()

    print("Scaffold only — implement COCO dataset, vocabulary, and training loop.")
    print(f"Planned config: backbone={args.backbone}, cell={args.cell}, epochs={args.epochs}")
    print(f"COCO root: {args.coco_root}")


if __name__ == "__main__":
    main()
