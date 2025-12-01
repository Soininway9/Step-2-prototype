import argparse, json, numpy as np, faiss, pathlib

def build_faiss(embeddings: np.ndarray, nlist=256, use_hnsw_quantizer=True):
    d = embeddings.shape[1]
    if use_hnsw_quantizer:
        quant = faiss.IndexHNSWFlat(d, 32)
    else:
        quant = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_INNER_PRODUCT)
    faiss.normalize_L2(embeddings)
    index.train(embeddings)
    index.add(embeddings)
    return index

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--embeddings', type=str, required=True)
    ap.add_argument('--meta', type=str, required=True)
    ap.add_argument('--out', type=str, required=True)
    ap.add_argument('--nlist', type=int, default=256)
    ap.add_argument('--hnsw', action='store_true', help='Use HNSW quantizer')
    args = ap.parse_args()

    E = np.load(args.embeddings).astype('float32')
    index = build_faiss(E, nlist=args.nlist, use_hnsw_quantizer=args.hnsw)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, out_path.as_posix())
    print(f"Wrote FAISS index -> {out_path}")

    # copy meta next to index for convenience
    meta_out = out_path.with_suffix('.meta.json')
    meta_out.write_text(pathlib.Path(args.meta).read_text(encoding='utf-8'), encoding='utf-8')
    print(f"Copied meta -> {meta_out}")

if __name__ == '__main__':
    main()
