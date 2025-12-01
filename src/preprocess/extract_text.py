import argparse, pathlib, subprocess, json, os
from typing import List

# Tries to extract embedded text; falls back to OCR via Tesseract if needed.
try:
    from pdfminer.high_level import extract_text as pdfminer_extract_text
except Exception:
    pdfminer_extract_text = None

def extract_text_from_pdf(pdf_path: pathlib.Path) -> List[str]:
    pages_text = []
    if pdfminer_extract_text is not None:
        try:
            full_text = pdfminer_extract_text(pdf_path.as_posix())
            # naive split by form-feed; some PDFs won't preserve pages exactly
            pages_text = full_text.split('\f')
            if len(pages_text) > 1:
                return pages_text
        except Exception:
            pass
    # Fallback: OCR per page via pdftoppm + tesseract
    tmp_dir = pdf_path.parent / f"__ocr_{pdf_path.stem}"
    tmp_dir.mkdir(exist_ok=True)
    ppm_prefix = tmp_dir / "page"
    subprocess.run(['pdftoppm', '-r', '300', pdf_path.as_posix(), ppm_prefix.as_posix()], check=True)
    i = 1
    while True:
        ppm = tmp_dir / f"page-{i:01d}.ppm"
        if not ppm.exists():
            break
        txt_out = tmp_dir / f"page-{i:01d}.txt"
        subprocess.run(['tesseract', ppm.as_posix(), txt_out.with_suffix('').as_posix()], check=True)
        pages_text.append(txt_out.read_text(encoding='utf-8') if txt_out.exists() else '')
        i += 1
    # cleanup could be added
    return pages_text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', type=str, required=True, help='Folder with PDFs')
    ap.add_argument('--out', dest='outp', type=str, required=True, help='Output folder for per-page text files')
    args = ap.parse_args()
    in_dir = pathlib.Path(args.inp)
    out_dir = pathlib.Path(args.outp)
    out_dir.mkdir(parents=True, exist_ok=True)
    for pdf in sorted(in_dir.glob('*.pdf')):
        pages = extract_text_from_pdf(pdf)
        for i, txt in enumerate(pages):
            (out_dir / f"{pdf.stem}_p{i}.txt").write_text(txt, encoding='utf-8')

if __name__ == '__main__':
    main()
