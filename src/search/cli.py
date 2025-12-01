import argparse, pathlib, json, numpy as np, faiss
from PIL import Image
import torch, open_clip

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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--query_image', type=str, required=True)
    ap.add_argument('--index', type=str, default='faiss_index/index.ivf')
    ap.add_argument('--meta', type=str, default='embeddings/meta.json')
    ap.add_argument('--topk', type=int, default=10)
    ap.add_argument('--clip_model', type=str, default='ViT-L-14')
    ap.add_argument('--clip_pretrained', type=str, default='openai')
    ap.add_argument('--device', type=str, default='cpu')
    args = ap.parse_args()

    model, preprocess = load_clip(args.clip_model, args.clip_pretrained, device=args.device)
    q = embed_image(model, preprocess, args.device, pathlib.Path(args.query_image))

    index = faiss.read_index(args.index)
    faiss.normalize_L2(q)
    D, I = index.search(q, args.topk)

    meta = json.loads(pathlib.Path(args.meta).read_text(encoding='utf-8'))
    for rank, (dist, idx) in enumerate(zip(D[0], I[0]), start=1):
        item = meta[int(idx)]
        print(f"{rank:>2}. score={float(dist):.4f}  doc={item['doc_id']}  page={item['page']}  image={item['image']}")

if __name__ == '__main__':
    main()
