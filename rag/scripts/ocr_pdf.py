"""OCR a scanned PDF to a .txt next to it (only needed for PDFs without a text layer).
python -m rag.scripts.ocr_pdf rag/docs/tnau_apple.pdf"""
import sys
from pathlib import Path

import fitz
from rapidocr_onnxruntime import RapidOCR


def main(pdf):
    ocr, out = RapidOCR(), []
    for i, page in enumerate(fitz.open(pdf), start=1):
        pix = page.get_pixmap(dpi=150)
        res, _ = ocr(pix.tobytes("png"))
        lines = [r[1] for r in (res or [])]
        out.append(f"=== page {i} ===\n" + "\n".join(lines))
        print("page", i, len(lines), flush=True)
    Path(pdf).with_suffix(".txt").write_text("\n\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
