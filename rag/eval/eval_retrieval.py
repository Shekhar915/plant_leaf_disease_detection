"""Retrieval check on the small starter question set (run from the repository root):
  python -m rag.eval.eval_retrieval [--backend tfidf|embeddings]

recall@k = share of questions where a chunk of the expected document is in the top k.
MRR      = mean of 1 / rank of the first chunk of the expected document.
The question set is small and written by the project team, so treat the numbers as a smoke test,
not as a benchmark."""
import argparse
import json
from pathlib import Path

from ..src.retriever import Retriever


def evaluate(backend=None, ks=(1, 3, 5)):
    questions = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
    r = Retriever(backend=backend)
    ranks = []
    for item in questions:
        hits = r.search(item["q"], k=max(ks))
        rank = next((i for i, (c, _) in enumerate(hits, start=1) if c.doc == item["doc"]), None)
        ranks.append(rank)
    out = {f"recall@{k}": sum(1 for x in ranks if x and x <= k) / len(ranks) for k in ks}
    out["MRR"] = sum(1 / x for x in ranks if x) / len(ranks)
    out["n_questions"] = len(ranks)
    out["missed"] = [q["q"] for q, x in zip(questions, ranks) if not x]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None)
    res = evaluate(ap.parse_args().backend)
    print(json.dumps(res, indent=2))
