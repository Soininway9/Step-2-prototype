import argparse, json, pathlib, numpy as np, faiss, csv

def load_splits(splits_dir: pathlib.Path):
    # expects CSVs with columns: query_image, target_doc_id, target_page
    data = {}
    for name in ['train','val','test']:
        p = splits_dir / f"{name}.csv"
        if p.exists():
            rows = []
            with p.open('r', encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    rows.append(r)
            data[name] = rows
    return data

def evaluate(index_path, meta_path, split_rows, topk=10):
    import torch, open_clip
    from PIL import Image
    def load_clip(model_name='ViT-L-14', pretrained='openai', device='cpu'):
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=device)
        model.eval()
        return model, preprocess
    def embed_image(model, preprocess, device, img_path):
        img = Image.open(img_path).convert('RGB')
        img = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            feats = model.encode_image(img)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype('float32')

    model, preprocess = load_clip()
    index = faiss.read_index(index_path)
    meta = json.loads(pathlib.Path(meta_path).read_text(encoding='utf-8'))

    hits_at_1 = hits_at_5 = hits_at_10 = 0
    n = len(split_rows)
    for row in split_rows:
        q = embed_image(model, preprocess, 'cpu', pathlib.Path(row['query_image']))
        faiss.normalize_L2(q)
        D, I = index.search(q, topk)
        candidates = [meta[int(i)] for i in I[0]]
        target_doc = row['target_doc_id']
        ranked_docs = [c['doc_id'] for c in candidates]
        if target_doc == ranked_docs[0]:
            hits_at_1 += 1
        if target_doc in ranked_docs[:5]:
            hits_at_5 += 1
        if target_doc in ranked_docs[:10]:
            hits_at_10 += 1
    return {
        'Recall@1': hits_at_1 / n if n else 0.0,
        'Recall@5': hits_at_5 / n if n else 0.0,
        'Recall@10': hits_at_10 / n if n else 0.0,
        'N': n
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', type=str, required=True)
    ap.add_argument('--index', type=str, required=True)
    ap.add_argument('--meta', type=str, required=True)
    args = ap.parse_args()

    splits = load_splits(pathlib.Path(args.splits))
    if 'test' not in splits:
        print('No test split found. Add data/splits/test.csv')
        return
    metrics = evaluate(args.index, args.meta, splits['test'])
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
