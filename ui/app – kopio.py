# --- Windows OpenMP + warnings ---
import os, warnings
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore", message="QuickGELU mismatch")

# --- Standard imports ---
import sys
import json
import pathlib
import tempfile

import numpy as np
from PIL import Image
import streamlit as st
import faiss
import torch
import open_clip
import fitz  # PyMuPDF for PDF pages
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------- Helpers ----------

def load_config():
    cfg_path = ROOT / "configs" / "default.yaml"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {
        "paths": {
            "images": "data/images",
            "embeddings_dir": "embeddings",
            "faiss_index": "faiss_index/index.ivf",
        },
        "search": {"topk": 5},
        "query": {"device": "cpu", "pad_to_index_dim": True},
    }


def render_pdf_to_images(pdf_bytes: bytes, dpi: int = 300):
    """Return list of PIL images for each page."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp.flush()
        path = tmp.name
    doc = fitz.open(path)
    pages = []
    for p in doc:
        pix = p.get_pixmap(dpi=dpi, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        pages.append(img)
    doc.close()
    return pages


def load_clip_model(device="cpu"):
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
    model.to(device)
    model.eval()
    return model, preprocess


@st.cache_resource(show_spinner=False)
def get_clip_cached(device="cpu"):
    return load_clip_model(device=device)


@st.cache_resource(show_spinner=False)
def load_faiss(index_path: str):
    return faiss.read_index(index_path)


def embed_image(model, preprocess, device, img: Image.Image) -> np.ndarray:
    x = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = model.encode_image(x)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy().astype("float32")


# ---------- UI ----------

def main():
    st.set_page_config(page_title="Drawing Finder (FAISS test UI)", layout="wide")
    st.title("🔎 Drawing Finder — FAISS Test UI")
    st.write("This is a minimal test UI using the same logic as `test_search.py`.")

    cfg = load_config()
    device = cfg.get("query", {}).get("device", "cpu")
    pad_to_index_dim = bool(cfg.get("query", {}).get("pad_to_index_dim", True))

       # Paths
    default_index = str(ROOT / cfg["paths"].get("faiss_index", "faiss_index/index.ivf"))
    default_meta  = str((ROOT / cfg["paths"].get("embeddings_dir", "embeddings")) / "meta.json")
    images_dir    = ROOT / cfg["paths"].get("images", "data/images")
    topk_default  = int(cfg["search"].get("topk", 5))


    with st.sidebar:
        st.header("Settings")
        index_path = st.text_input("FAISS index path", value=default_index)
        meta_path  = st.text_input("Meta JSON path", value=default_meta)
        topk       = st.slider("Top-K results", 1, 20, topk_default, 1)
        st.caption(f"Images dir: `{images_dir}`")

    st.subheader("Query input")
    mode = st.radio("Input type", ["Upload image", "Upload PDF"], horizontal=True)
    uploaded = st.file_uploader("Upload PNG/JPG or PDF", type=["png", "jpg", "jpeg", "pdf"])

    if uploaded is None:
        st.info("Upload a drawing image or PDF page to run a search.")
        return

    # ---- Build query image ----
    try:
        is_pdf = uploaded.type == "application/pdf" or uploaded.name.lower().endswith(".pdf")
        if is_pdf:
            pages = render_pdf_to_images(uploaded.getvalue(), dpi=300)
            if not pages:
                st.error("Could not render any pages from PDF.")
                return
            page_idx = st.number_input("PDF page (0-based)", min_value=0, max_value=len(pages)-1, value=0, step=1)
            pil_query = pages[page_idx]
            st.image(pil_query, caption=f"Query PDF page #{page_idx}", width="stretch")
        else:
            pil_query = Image.open(uploaded).convert("RGB")
            st.image(pil_query, caption="Query image", width="stretch")
    except Exception as e:
        st.error(f"Failed to read input: {e}")
        return

    if st.button("Run search"):
        # ----- Load model -----
        try:
            with st.spinner("Loading CLIP model..."):
                model, preprocess = get_clip_cached(device=device)
        except Exception as e:
            st.error(f"Failed to load CLIP model: {e}")
            return

        # ----- Load FAISS + meta -----
        try:
            with st.spinner("Loading index and metadata..."):
                index = load_faiss(index_path.strip())
                with open(meta_path.strip(), "r", encoding="utf-8") as f:
                    meta = json.load(f)
            if not isinstance(meta, list) or len(meta) == 0:
                st.error("Meta JSON is empty or invalid.")
                return
        except Exception as e:
            st.error(f"Failed to load index/meta: {e}")
            return

        # ----- Embed + search -----
        try:
            with st.spinner("Embedding query & searching..."):
                q = embed_image(model, preprocess, device, pil_query).astype("float32")
                faiss.normalize_L2(q)

                index_d = int(index.d)
                q_d = int(q.shape[1])

                if q_d != index_d:
                    if pad_to_index_dim and q_d < index_d:
                        pad_width = index_d - q_d
                        q = np.concatenate([q, np.zeros((1, pad_width), dtype=q.dtype)], axis=1)
                    else:
                        st.error(
                            f"Query dim {q_d} != index dim {index_d}. "
                            "Enable query.pad_to_index_dim or rebuild index."
                        )
                        return

                D, I = index.search(q, int(topk))
        except Exception as e:
            st.error(f"Search failed: {e}")
            return

           # ----- Show results -----
        st.subheader("Results")
        if I is None or len(I) == 0 or len(I[0]) == 0:
            st.info("No results. Try another query.")
            return

        images_dir_path = pathlib.Path(images_dir)
        cols = st.columns(5)
        num_items = len(meta)

        # Optional: show raw FAISS output for debugging
        st.write("Raw FAISS output:")
        st.write("D:", D)
        st.write("I:", I)

        for rank, (dist, idx) in enumerate(zip(D[0], I[0]), start=1):
            idx = int(idx)
            if idx < 0 or idx >= num_items:
                continue

            item = meta[idx]
            drawing_id = item.get("doc_id", "?")      # e.g. FD-20252001
            page_no    = item.get("page", "?")
            img_name   = item.get("image", "")
            img_path   = images_dir_path / img_name

            with cols[(rank - 1) % 5]:
                if img_path.exists():
                    st.image(str(img_path), width="stretch")

                # Main line: rank + drawing number + score
                st.markdown(
                    f"**#{rank} – {drawing_id}**  \n"
                    f"*score: {float(dist):.4f}*"
                )

                # Extra info for ERP lookup / debugging
                st.caption(f"page: {page_no} • file: `{img_name}`")

                # Full path (easy to copy if needed)
                st.code(str(img_path), language="text")
    

if __name__ == "__main__":
    main()
