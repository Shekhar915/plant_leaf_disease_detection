"""Load the knowledge documents, cut them into chunks and search them.

Two search backends:
  tfidf       - no downloads needed, good enough for a small knowledge base (default)
  embeddings  - sentence-transformers, needs `pip install sentence-transformers`
"""
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"      # downloaded reference PDFs (and .txt from OCR)

DOC_TITLES = {
    "tnau_apple": "TNAU IPM package: Apple (Tamil Nadu Agricultural University)",
    "illinois_managing_diseases": "Illinois Extension: Managing Diseases",
    "lsu_plant_disease_guide_2026": "LSU AgCenter: 2026 Louisiana Plant Disease Management Guide",
    "uw_tar_spot": "UW-Madison: Tar Spot of Trees and Shrubs",
}
_TAGS = {
    "apple_scab": re.compile(r"apple scab|venturia|\bscab\b", re.I),
    "black_rot": re.compile(r"black rot|frog-?eye|botryosphaeria", re.I),
    "cedar_apple_rust": re.compile(r"cedar|juniper|gymnosporangium|apple rust", re.I),
}


@dataclass
class Chunk:
    id: str
    doc: str            # file name without extension
    disease: str        # apple_scab, black_rot, cedar_apple_rust, healthy or general
    title: str
    heading: str
    text: str
    meta: dict = field(default_factory=dict)


def _split_front_matter(raw):
    meta = {}
    if raw.startswith("---"):
        end = raw.find("\n---", 3)
        if end != -1:
            for line in raw[3:end].strip().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            raw = raw[end + 4:]
    return meta, raw


def load_chunks(data_dir=DATA_DIR):
    """One chunk per '## heading' section. The title and heading are added to the text so a
    chunk still makes sense on its own."""
    chunks = []
    for path in sorted(Path(data_dir).glob("*.md")):
        meta, body = _split_front_matter(path.read_text(encoding="utf-8"))
        title = meta.get("title", path.stem)
        parts = re.split(r"^## +", body, flags=re.M)
        for i, part in enumerate(parts[1:], start=1):
            heading, _, text = part.partition("\n")
            text = text.strip()
            if not text:
                continue
            chunks.append(Chunk(id=f"{path.stem}#{i}", doc=path.stem, disease=meta.get("disease", "general"),
                                title=title, heading=heading.strip(),
                                text=f"{title}. {heading.strip()}. {text}", meta=meta))
    if not chunks:
        raise FileNotFoundError(f"no .md documents with '## ' sections found in {data_dir}")
    return chunks


def _tag_disease(text):
    counts = {d: len(rx.findall(text)) for d, rx in _TAGS.items()}
    best = max(counts, key=counts.get)
    top = counts[best]
    if top >= 2 and sum(1 for v in counts.values() if v == top) == 1:
        return best
    return "general"


def _windows(text, size=1000, overlap=150):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()
    step = size - overlap
    for start in range(0, len(text), step):
        piece = text[start:start + size].strip()
        if len(piece) >= 200:
            yield piece
        if start + size >= len(text):
            break


def load_pdf_chunks(docs_dir=DOCS_DIR):
    """Cached in rag/vectorstore/pdf_chunks.json; rebuilt automatically when a file in docs/ changes."""
    import json
    docs_dir = Path(docs_dir)
    if not docs_dir.exists():
        return []
    files = sorted(docs_dir.glob("*.pdf")) + sorted(docs_dir.glob("*.txt"))
    stamp = {f.name: [f.stat().st_size, int(f.stat().st_mtime)] for f in files}
    cache = docs_dir.parent / "vectorstore" / "pdf_chunks.json"
    try:
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved["stamp"] == stamp:
            return [Chunk(**c) for c in saved["chunks"]]
    except Exception:
        pass
    chunks = _build_pdf_chunks(docs_dir)
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps({"stamp": stamp, "chunks": [c.__dict__ for c in chunks]}), encoding="utf-8")
    return chunks


def _build_pdf_chunks(docs_dir):
    """Chunks from reference PDFs (text layer via pypdf) and .txt files (OCR output of scanned PDFs).
    Each chunk keeps its document and page, so answers can cite them."""
    chunks = []
    docs_dir = Path(docs_dir)
    if not docs_dir.exists():
        return chunks
    for path in sorted(docs_dir.glob("*.pdf")) + sorted(docs_dir.glob("*.txt")):
        if path.suffix == ".pdf" and path.with_suffix(".txt").exists():
            continue                                    # scanned PDF: use its OCR text instead
        title = DOC_TITLES.get(path.stem, path.stem.replace("_", " "))
        if path.suffix == ".pdf":
            from pypdf import PdfReader
            pages = [(i, p.extract_text() or "") for i, p in enumerate(PdfReader(str(path)).pages, start=1)]
        else:
            raw = path.read_text(encoding="utf-8")
            pages = [(int(m.group(1)), m.group(2)) for m in re.finditer(r"=== page (\d+) ===\n(.*?)(?=\n=== page|\Z)", raw, re.S)]
        for page, text in pages:
            for j, piece in enumerate(_windows(text), start=1):
                chunks.append(Chunk(id=f"{path.stem}#p{page}.{j}", doc=path.stem, disease=_tag_disease(piece), title=title,
                                    heading=f"page {page}", text=f"{title}. Page {page}. {piece}", meta={"page": page}))
    return chunks


def load_all_chunks():
    return load_chunks() + load_pdf_chunks()


class Retriever:
    def __init__(self, chunks=None, backend=None):
        self.chunks = chunks or load_all_chunks()
        self.backend = backend or os.environ.get("RAG_BACKEND", "tfidf")
        texts = [c.text for c in self.chunks]
        if self.backend == "embeddings":
            from sentence_transformers import SentenceTransformer
            name = os.environ.get("RAG_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
            self.model = SentenceTransformer(name)
            self.matrix = self.model.encode(texts, normalize_embeddings=True)
        elif self.backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
            self.matrix = self.vectorizer.fit_transform(texts)
        else:
            raise ValueError("backend must be 'tfidf' or 'embeddings'")

    def _scores(self, query):
        if self.backend == "embeddings":
            q = self.model.encode([query], normalize_embeddings=True)[0]
            return self.matrix @ q
        q = self.vectorizer.transform([query])
        return (self.matrix @ q.T).toarray().ravel()

    def search(self, query, k=4, disease=None):
        """Top-k chunks. With `disease`, chunks about that disease come first and at most one
        'general' chunk (comparison / safety) is added, so general text cannot crowd out the disease text."""
        scores = self._scores(query)
        order = np.argsort(-scores)
        ranked = [(self.chunks[i], float(scores[i])) for i in order]
        if not disease:
            return ranked[:k]
        own = [h for h in ranked if h[0].disease == disease][:max(k - 1, 1)]
        general = [h for h in ranked if h[0].disease == "general"][:1]
        return sorted(own + general, key=lambda h: -h[1])[:k]
