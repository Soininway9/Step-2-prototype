# UI Quick Start (Streamlit)

1) Activate your environment and install dependencies:
```
pip install -r requirements.txt
pip install -r ui/requirements_ui.txt
```

2) Ensure you have built the index first:
```
python -m src.preprocess.render_pdf --in data/raw_pdfs --out data/images --dpi 350
python -m src.preprocess.extract_text --in data/raw_pdfs --out data/annotations/text
python -m src.embed.build --images data/images --texts data/annotations/text --out embeddings
python -m src.index.build --embeddings embeddings/fused.npy --meta embeddings/meta.json --out faiss_index/index.ivf --nlist 256 --hnsw
```

3) Launch the UI:
```
streamlit run ui/app.py
```

4) In the UI:
- Upload a **PNG/JPG** (or a **PDF**, choose page) as your **query**.
- The app loads your **FAISS index** and **meta.json**, embeds your query with CLIP, and shows **Top-K matches** with **image previews** and **scores**.
