# --- Windows OpenMP workaround (dev only) ---
import os, warnings
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore", message="QuickGELU mismatch")

import json
import time
import traceback
import pathlib

import numpy as np
from PIL import Image
import faiss
import torch
import open_clip

ROOT = pathlib.Path(__file__).resolve().parent

# ---- CONFIG: paths ----
INDEX_PATH = ROOT / "faiss_index" / "index.ivf"
META_PATH  = ROOT / "embeddings" / "meta.json"
IMAGES_DIR = ROOT / "data" / "images"
TOPK = 5


def load_clip_model(device="cpu"):
    print(f"[1/5] Loading CLIP model on device={device}...", flush=True)
    t0 = time.time()
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
    model.to(device)
    model.eval()
    print(f"       CLIP loaded in {time.time() - t0:.1f} s", flush=True)
    return model, preprocess


def embed_image(model, preprocess, device, pil_img: Image.Image) -> np.ndarray:
    print("[3/5] Embedding query image...", flush=True)
    x = preprocess(pil_img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = model.encode_image(x)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy().astype("float32")


def main():
    print("=== Test search without UI ===", flush=True)
    print(f"Project root: {ROOT}", flush=True)

    # 0) Check paths
    print(f"Index path: {INDEX_PATH}", flush=True)
    print(f"Meta path : {META_PATH}", flush=True)
    print(f"Images dir: {IMAGES_DIR}", flush=True)

    if not INDEX_PATH.exists():
        print("ERROR: index file not found. Did you build faiss_index/index.ivf?", flush=True)
        return
    if not META_PATH.exists():
        print("ERROR: meta.json not found. Did you build embeddings/meta.json?", flush=True)
        return
    if not IMAGES_DIR.exists():
        print("ERROR: images dir not found. Expected data/images/", flush=True)
        return

    pngs = sorted(IMAGES_DIR.glob("*.png"))
    if not pngs:
        print(f"ERROR: No PNG files found in {IMAGES_DIR}", flush=True)
        return

    query_img_path = pngs[0]
    print(f"[2/5] Using query image: {query_img_path.name}", flush=True)

    device = "cpu"
    model, preprocess = load_clip_model(device=device)

    # 2) Load index + meta
    print("[2.5/5] Loading FAISS index and meta...", flush=True)
    t0 = time.time()
    index = faiss.read_index(str(INDEX_PATH))
    meta  = json.loads(META_PATH.read_text(encoding="utf-8"))
    print(f"       Loaded index+meta in {time.time() - t0:.2f} s", flush=True)
    print(f"       Index dim: {index.d}, entries in meta: {len(meta)}", flush=True)

    # 3) Embed query
    pil_query = Image.open(query_img_path)
    q = embed_image(model, preprocess, device, pil_query)
    faiss.normalize_L2(q)
    print(f"       Query embedding shape: {q.shape}", flush=True)

    # 4) Pad query if index dim > image dim (fused index case)
    if q.shape[1] != index.d:
        print(f"[4/5] Query dim {q.shape[1]} != index dim {index.d}, padding...", flush=True)
        if q.shape[1] < index.d:
            pad = np.zeros((1, index.d - q.shape[1]), dtype=q.dtype)
            q = np.concatenate([q, pad], axis=1)
            print(f"       After padding, query shape: {q.shape}", flush=True)
        else:
            print("ERROR: Query dimension larger than index dimension. Rebuild index.", flush=True)
            return

    # 5) Search
    print("[5/5] Searching...", flush=True)
    D, I = index.search(q, TOPK)

    print("\n=== Results ===", flush=True)
    print("D:", D, flush=True)
    print("I:", I, flush=True)


    print("\n=== Results ===", flush=True)
    if I is None or len(I) == 0 or len(I[0]) == 0:
        print("No neighbors returned by FAISS (index might be empty?).", flush=True)
        return

    for rank, (dist, idx) in enumerate(zip(D[0], I[0]), start=1):
        item = meta[int(idx)]
        print(
            f"{rank:2d}. score={float(dist):.4f}  "
            f"doc={item.get('doc_id','?')}  "
            f"page={item.get('page','?')}  "
            f"image={item.get('image','?')}",
            flush=True,
        )


if __name__ == "__main__":
    print(">>> Running test_search.py", flush=True)
    try:
        main()
    except Exception:
        print("!!! Unhandled exception in test_search.py:", flush=True)
        traceback.print_exc()
