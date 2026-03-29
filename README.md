# Image Captioning — Comparative Web Demo

Web application and **PyTorch** modules for **encoder–decoder image captioning** (CNN + LSTM/GRU), aligned with a comparative study of captioning architectures (VGG / ResNet encoders; LSTM / GRU decoders; MS COCO–style evaluation).

## Abstract (project summary)

Image captioning maps visual content to short natural-language descriptions. Encoder–decoder methods use a **CNN** to encode the image into a feature vector and an **RNN** (often **LSTM** or **GRU**) to decode a sentence. This repo includes:

- **Paper-style modules** (`src/models/`) — `CNNEncoder` (VGG19, ResNet50, ResNet152) + `CaptionDecoder` (LSTM or GRU) + `NICCaptioner`.
- **Interactive demo** — upload an image, run **BLIP** and/or **GIT** (both trained on COCO) to compare two strong captioning systems **without** training locally.
- **Optional “read aloud”** — browser text-to-speech for the generated caption.

**Keywords:** Image captioning, deep learning, CNN, RNN, LSTM, GRU, ResNet, VGG19, encoder, decoder, MS COCO.

## Quick start

### 1. Clone and environment

```bash
cd image-captioning-web
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the server

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

The **first** caption request downloads pretrained weights from Hugging Face (network required; disk ~1–2 GB total for both models). CPU works; GPU speeds up inference.

### 3. Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: image captioning web app and NIC modules"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/image-captioning-web.git
git push -u origin main
```

Replace `YOUR_USERNAME` and repo name. Add a **`.gitignore`** (included) so checkpoints and `venv` are not committed.

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Web UI |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/models` | Lists demo models (BLIP, GIT) |
| `POST` | `/api/caption?model=blip` | Single caption (`model`: `blip` or `git`) |
| `POST` | `/api/compare` | Both captions for side-by-side comparison |

Multipart form field: `file` (image).

## Training your own NIC model

`train.py` is a **scaffold**. Full COCO training needs:

- MS COCO images + captions (`pycocotools` or similar),
- Vocabulary (word frequency threshold, special tokens),
- Teacher-forcing loss on the decoder,
- Checkpoint saving under `checkpoints/` (gitignored).

After you implement the loop, you can load weights into `NICCaptioner` and extend the API to use your checkpoint instead of BLIP/GIT.

## Documentation

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Encoder–decoder layout and how the demo relates to custom training.

## Project layout

```
image-captioning-web/
├── main.py                 # FastAPI app
├── train.py                # Training scaffold
├── requirements.txt
├── static/                 # UI (HTML / CSS / JS)
├── src/
│   ├── inference_hf.py     # BLIP + GIT demo inference
│   └── models/
│       ├── encoder.py      # VGG19 / ResNet CNN encoder
│       ├── decoder.py      # LSTM / GRU decoder
│       └── nic_model.py    # Full NIC captioner
└── docs/
    └── ARCHITECTURE.md
```

## Comparative study note

Empirical papers often compare **VGG vs ResNet** encoders and **LSTM vs GRU** decoders using loss and perplexity on COCO. The **web demo** uses two different **pretrained** transformers (BLIP and GIT) so reviewers can try captions immediately. The **PyTorch** code in `src/models/` matches the **classical NIC-style** setup described in such studies for when you train or fine-tune your own models.

## License

MIT (adjust if your institution requires another license).

## References (examples)

See your full reference list in the thesis/paper; starter topics include NIC (encoder–decoder captioning), MS COCO, ResNet, VGG, LSTM/GRU, and image-captioning surveys.
