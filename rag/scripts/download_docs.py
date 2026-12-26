"""Download the reference PDFs listed in rag/docs/SOURCES.md.   python -m rag.scripts.download_docs"""
from pathlib import Path

import requests

DOCS = Path(__file__).resolve().parents[1] / "docs"
FILES = {
    "tnau_apple.pdf": "https://agritech.tnau.ac.in/crop_protection/crop_pdf/apple.pdf",
    "illinois_managing_diseases.pdf": "https://extension.illinois.edu/sites/default/files/managing_diseases_2022web.pdf",
    "uw_tar_spot.pdf": "https://pddc.wisc.edu/wp-content/blogs.dir/39/files/Fact_Sheets/FC_PDF/Tar_Spot_of_Trees_and_Shrubs.pdf",
    "lsu_plant_disease_guide_2026.pdf": "https://www.lsuagcenter.com/~/media/system/5/3/6/2/5362dc7005424f25e11bf12d4325a3f3/p1802b_2026-louisianaplantdiseasemanagementguide_rh326pdf.pdf",
}

if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    for name, url in FILES.items():
        target = DOCS / name
        if target.exists():
            print("have", name)
            continue
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=120)
            if r.content[:4] != b"%PDF":
                raise ValueError("not a PDF")
            target.write_bytes(r.content)
            print("downloaded", name)
        except Exception as e:
            print("FAILED", name, e, "- save it by hand into rag/docs/")
