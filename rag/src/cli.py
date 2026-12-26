"""Try the chatbot from the terminal (run from the repository root):

  python -m rag.src.cli --question "What does apple scab look like?"
  python -m rag.src.cli --question "What should I do?" --image leaf.jpg --checkpoint rag/checkpoints/convnext_tiny_plantwild.pth
"""
import argparse
import json

from .chatbot import AppleAdvisor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--question", required=True)
    p.add_argument("--image")
    p.add_argument("--checkpoint")
    p.add_argument("--backend", choices=["tfidf", "embeddings"], default=None)
    p.add_argument("--llm", choices=["extractive", "gemini"], default=None)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()

    from .llm import get_llm
    from .retriever import Retriever
    advisor = AppleAdvisor(retriever=Retriever(backend=a.backend), llm=get_llm(a.llm))

    diagnosis = None
    if a.image and a.checkpoint:
        from .classifier import diagnose
        diagnosis, _, _ = diagnose(a.image, a.checkpoint)
        print(f"Model {diagnosis['model']}: {diagnosis['label']} ({diagnosis['confidence']:.0%}); {diagnosis['cam_summary']}\n")

    res = advisor.ask(a.question, diagnosis)
    if a.json:
        print(json.dumps(res, indent=2))
        return
    print(res["answer"])
    if res["sources"]:
        print("\nSources:")
        for s in res["sources"]:
            print(f"  [{s['n']}] {s['title']} - {s['heading']} (score {s['score']})")
    if res["flags"]:
        print("\nflags:", ", ".join(res["flags"]))


if __name__ == "__main__":
    main()
