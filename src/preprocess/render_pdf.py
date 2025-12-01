import argparse, pathlib
import fitz  # PyMuPDF

def render_pdf(pdf_path: pathlib.Path, out_dir: pathlib.Path, dpi: int = 350):
    doc = fitz.open(pdf_path.as_posix())
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = pdf_path.stem
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        out_file = out_dir / f"{stem}_p{i}.png"
        pix.save(out_file.as_posix())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', type=str, required=True, help='Folder with PDFs')
    ap.add_argument('--out', dest='outp', type=str, required=True, help='Output folder for images')
    ap.add_argument('--dpi', type=int, default=350)
    args = ap.parse_args()
    in_dir = pathlib.Path(args.inp)
    out_dir = pathlib.Path(args.outp)
    for pdf in sorted(in_dir.glob('*.pdf')):
        render_pdf(pdf, out_dir, dpi=args.dpi)

if __name__ == '__main__':
    main()
