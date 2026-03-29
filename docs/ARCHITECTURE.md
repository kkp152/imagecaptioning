# System architecture (paper-aligned)

## Overview

Image captioning maps an image to a natural-language sentence. Classical **encoder–decoder** pipelines use:

1. **Encoder (CNN)** — A pretrained convolutional network (e.g. VGG19, ResNet50/152) extracts a fixed-size **image embedding** from the input image (often 224×224 or 256×256, ImageNet normalization).
2. **Decoder (RNN)** — An LSTM or GRU generates words one at a time, conditioned on the image embedding and previously generated tokens. Special tokens include `<start>`, `<end>`, `<pad>`, `<unk>`.

This repository implements that split in `src/models/` (`CNNEncoder`, `CaptionDecoder`, `NICCaptioner`).

## Training vs web demo

| Piece | Purpose |
|--------|--------|
| `src/models/` | PyTorch modules for **training** your own checkpoints on MS COCO (or fine-tuning). |
| `src/inference_hf.py` | **Pretrained** BLIP and GIT models (COCO) for the web UI — no local training required. |

The demo models are **not** the same weights as a custom ResNet152+LSTM run, but they illustrate **comparative captioning** (two architectures side by side) and match the **task** described in the paper (image → caption on COCO-style data).

## Optional: text-to-speech

The browser UI uses the **Web Speech API** (“Read aloud”) so captions can be heard without extra server dependencies. This mirrors the paper’s pipeline step “caption → speech” in a lightweight way.

## References

See the main `README.md` for the abstract, keywords, and citation-style reference list aligned with your comparative study.
