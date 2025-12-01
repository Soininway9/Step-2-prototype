# Step 3 — Model Development & Testing (PDF Drawing Recognition)

This repository contains the Step 3 deliverable for your drawing/PDF recognition project.
It **reuses Step 1–2** ingestion & preprocessing and **adds** embeddings, fusion, FAISS indexing,
search and evaluation.

## Quick start (outline)
1) Put a few sample PDFs into `data/raw_pdfs/`.
2) Render pages and extract text (uses Step 1–2 functions if available; otherwise built-in fallback):
```
python -m src.preprocess.render_pdf --in data/raw_pdfs --out data/images --dpi 350
python -m src.preprocess.extract_text --in data/raw_pdfs --out data/annotations/text
```
3) Build embeddings and fuse:
```
python -m src.embed.build --images data/images --texts data/annotations/text --out embeddings
```
4) Build FAISS index:
```
python -m src.index.build --embeddings embeddings/fused.npy --meta embeddings/meta.json --out faiss_index/index.ivf
```
5) Search:
```
python -m src.search.cli --query_image path/to/query.png --topk 10
```
6) Evaluate:
```
python -m src.eval.run --splits data/splits --index faiss_index/index.ivf --meta embeddings/meta.json
```

> **Note**: This skeleton lists dependencies in `requirements.txt`. Install them in your environment.
> It is designed to call your Step 1–2 functions if you have `src/ingest` and `src/preprocess` from earlier steps available in PYTHONPATH.
> If not, simple fallbacks are included here.

## Config
Edit `configs/default.yaml` to control model names, fusion weights, FAISS params, thresholds.
