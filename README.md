# 🖼️ AI Image Caption Generator

An AI-powered web application that generates multiple human-like captions for uploaded images using a pretrained BLIP transformer model.

---

## Features

- Upload any image (jpg/png)
- Generates 4 creative captions
- Uses sampling techniques for human-like variation
- Built with Streamlit for interactive UI

---

## Tech Stack

- Python
- HuggingFace Transformers (BLIP Model)
- PyTorch
- Streamlit

---

## How It Works

1. The uploaded image is processed using the BLIP model.
2. The model extracts visual features.
3. A transformer-based language model generates captions.
4. Sampling techniques are used to produce multiple diverse outputs.

---

## ▶How to Run Locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
