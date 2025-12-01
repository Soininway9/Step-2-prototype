import argparse, pathlib, json, numpy as np
from tqdm import tqdm

# Text embeddings
from sentence_transformers import SentenceTransformer

# Image embeddings via OpenCLIP
import torch
import open_clip
from PIL import Image

def load_clip(model_name='ViT-L-14', pretrained='openai', device='cpu'):
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=device)
    model.eval()
    return model, preprocess

def embed_image(model, preprocess, device, img_path):
    img = Image.open(img_path).convert('RGB')
    img = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        image_features = model.encode_image(img)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    return image_features.squeeze(0).cpu().numpy()

def embed_text(txt_model, txt):
    v = txt_model.encode([txt], convert_to_numpy=True, normalize_embeddings=True)[0]
    return v

def fuse(img_vec, txt_vec=None, layout_vec=None, a=0.7, b=0.25, g=0.05):
    parts = [a * img_vec]
    if txt_vec is not None:
        parts.append(b * txt_vec)
    if layout_vec is not None:
        parts.append(g * layout_vec)
    z = np.concatenate(parts)
    z = z / (np.linalg.norm(z) + 1e-9)
    return z.astype('float32')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', type=str, required=True)
    ap.add_argument('--texts', type=str, required=False, default=None)
    ap.add_argument('--out', type=str, required=True)
    ap.add_argument('--alpha', type=float, default=0.7)
    ap.add_argument('--beta', type=float, default=0.25)
    ap.add_argument('--gamma', type=float, default=0.05)
    ap.add_argument('--device', type=str, default='cpu')
    ap.add_argument('--clip_model', type=str, default='ViT-L-14')
    ap.add_argument('--clip_pretrained', type=str, default='openai')
    ap.add_argument('--text_model', type=str, default='sentence-transformers/all-MiniLM-L6-v2')
    args = ap.parse_args()

    img_dir = pathlib.Path(args.images)
    txt_dir = pathlib.Path(args.texts) if args.texts else None
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    clip_model, clip_preproc = load_clip(args.clip_model, args.clip_pretrained, device=device)
    txt_model = SentenceTransformer(args.text_model, device=device)

    image_paths = sorted(img_dir.glob('*.png'))
    fused = []
    meta = []
    for img_path in tqdm(image_paths, desc='Embedding'):
        img_vec = embed_image(clip_model, clip_preproc, device, img_path)
        txt_vec = None
        if txt_dir is not None:
            txt_path = txt_dir / (img_path.stem + '.txt')
            if txt_path.exists():
                txt = txt_path.read_text(encoding='utf-8')
                if txt.strip():
                    txt_vec = embed_text(txt_model, txt)
        z = fuse(img_vec, txt_vec, None, args.alpha, args.beta, args.gamma)
        fused.append(z)
        meta.append({'image': img_path.name, 'doc_id': img_path.stem.rsplit('_p', 1)[0], 'page': int(img_path.stem.rsplit('_p',1)[1]) if '_p' in img_path.stem else 0})

    fused = np.vstack(fused) if fused else np.zeros((0, 768), dtype='float32')
    np.save(out_dir / 'fused.npy', fused)
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f"Saved embeddings to {(out_dir / 'fused.npy').as_posix()} and meta.json")

if __name__ == '__main__':
    main()
