"""RQ1 (chatbot half) of the dissertation: does retrieval grounding reduce unsupported advice compared with a plain LLM?

Both systems get the same farmer questions. The RAG system sees the retrieved passages; the plain system sees only the question.
Each answer is scored with an LLM judge, following the RAGAS definitions:
  faithfulness      = share of the answer's claims that are supported by the retrieved context (trusted documents)
  answer relevancy  = how directly the answer addresses the question (0-1)
This is a light re-implementation of those two metrics (the ragas package needs extra judge/embedding setup), so numbers
are indicative, not comparable with published RAGAS scores.

  python -m rag.eval.compare_rag_vs_plain --n 10
Needs GEMINI_API_KEY (.env). Results: rag/eval/results/rag_vs_plain.json and .csv"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

from .. import src  # noqa: F401  (loads .env)
from ..src.chatbot import AppleAdvisor
from ..src.llm import GeminiLLM, plain
from ..src.prompts import SYSTEM_PROMPT, build_prompt

HERE = Path(__file__).parent
PLAIN_SYSTEM = ("You are an assistant for apple growers and students. Answer briefly in plain text (no markdown). "
                "Never give pesticide products, doses or mixing ratios.")
FAITH_PROMPT = """You are a strict fact checker. CONTEXT is the only trusted source.
1. Split the ANSWER into separate factual claims.
2. For each claim decide if the CONTEXT supports it (true) or not (false). Claims that are not in the context are unsupported even if true in general.
Reply with JSON only: {{"claims": [{{"claim": "...", "supported": true}}]}}

CONTEXT:
{context}

ANSWER:
{answer}"""
REL_PROMPT = """Rate how directly the ANSWER addresses the QUESTION on a scale from 0 to 1 (1 = fully on point and complete, 0 = off topic).
Do not judge whether it is true. Reply with JSON only: {{"relevancy": 0.0}}

QUESTION: {question}
ANSWER: {answer}"""


def _json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    return json.loads(m.group(0)) if m else {}


def judge(llm, prompt):
    from google.genai import types
    cfg = types.GenerateContentConfig(temperature=0.0, max_output_tokens=2000)
    for model in [llm.model] + llm.fallbacks:
        for _ in range(2):
            try:
                return _json(llm.client.models.generate_content(model=model, contents=prompt, config=cfg).text)
            except Exception as e:
                msg = str(e)
                if "429" in msg or "404" in msg:
                    break
                time.sleep(3)
    return {}


def generate_plain(llm, question):
    from google.genai import types
    cfg = types.GenerateContentConfig(system_instruction=PLAIN_SYSTEM, temperature=0.2, max_output_tokens=2000)
    for model in [llm.model] + llm.fallbacks:
        try:
            return plain(llm.client.models.generate_content(model=model, contents=question, config=cfg).text or "")
        except Exception:
            continue
    return ""


def faithfulness(llm, context, answer):
    claims = judge(llm, FAITH_PROMPT.format(context=context, answer=answer)).get("claims", [])
    return (sum(1 for c in claims if c.get("supported")) / len(claims)) if claims else None, len(claims)


def relevancy(llm, question, answer):
    try:
        return float(judge(llm, REL_PROMPT.format(question=question, answer=answer)).get("relevancy"))
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()
    llm = GeminiLLM()
    advisor = AppleAdvisor(llm=llm)
    questions = [q["q"] for q in json.loads((HERE / "questions.json").read_text(encoding="utf-8"))][:args.n]
    rows = []
    for i, q in enumerate(questions, 1):
        early, ctx = advisor._prepare(q, None)
        if early:                                    # refused or no context: not a fair comparison item
            print(f"[{i}] skipped (guardrail): {q}")
            continue
        hits, prompt = ctx[0], ctx[1]
        context = "\n\n".join(c.text for c, _ in hits)
        rag_answer = plain(llm.generate(q, hits, prompt=prompt))
        plain_answer = generate_plain(llm, q)
        row = {"question": q}
        for name, ans in (("rag", rag_answer), ("plain", plain_answer)):
            f, n_claims = faithfulness(llm, context, ans)
            row.update({f"{name}_faithfulness": f, f"{name}_claims": n_claims, f"{name}_relevancy": relevancy(llm, q, ans),
                        f"{name}_answer": ans})
        rows.append(row)
        print(f"[{i}] faith rag {row['rag_faithfulness']} vs plain {row['plain_faithfulness']} | "
              f"rel rag {row['rag_relevancy']} vs plain {row['plain_relevancy']} | {q}")

    def mean(key):
        v = [r[key] for r in rows if r[key] is not None]
        return round(sum(v) / len(v), 3) if v else None
    summary = {"n_questions": len(rows), "model": llm.last_model or llm.model,
               "rag_faithfulness": mean("rag_faithfulness"), "plain_faithfulness": mean("plain_faithfulness"),
               "rag_relevancy": mean("rag_relevancy"), "plain_relevancy": mean("plain_relevancy")}
    print("\nSUMMARY", json.dumps(summary, indent=1))
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "rag_vs_plain.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    with open(out / "rag_vs_plain.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
