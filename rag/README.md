# RAG module: apple leaf disease advisor

Image classifier + Grad-CAM + retrieval over a small knowledge base + answer generation.
The design and the data plan are in `../Apple_Disease_GradCAM_RAG_Chatbot_Plan.pdf`.

```
leaf photo -> classifier (checkpoint from the notebook) -> Grad-CAM summary
                                                              |
question ---------------------------------------------> AppleAdvisor
                                                              |
   knowledge base (data/*.md) -> chunks -> Retriever (tf-idf or embeddings) -> top chunks
                                                              |
                                      answer generator (extractive, or an LLM) -> answer + sources
```

## Layout
- `data/`  knowledge documents, one markdown file per topic, split into chunks at every `##` heading
- `src/retriever.py`  chunking, tf-idf search (default, no download) or sentence-transformers search
- `src/chatbot.py`  `AppleAdvisor`: uses the classifier result, retrieval, guardrails (see below)
- `src/llm.py`  answer generators: `extractive` (no API, default), `gemini` (needs `GEMINI_API_KEY`) or `anthropic` (needs an API key)
- `src/prompts.py`  system prompt and prompt template
- `src/classifier.py`  loads a notebook checkpoint, runs Grad-CAM, turns the result into the dict the advisor expects
- `src/cli.py`  command line demo
- `eval/`  24 starter questions and a retrieval check (recall@k, MRR)
- `tests/`  unit tests for retrieval and guardrails

## Guardrails
- questions asking for doses, mixing ratios or which product to use are refused and pointed to the label and the extension service
- classifier confidence below 0.7: the answer starts with an uncertainty note and the disease filter is not used
- if nothing relevant is found in the documents the advisor says so instead of guessing
- a disease named in the question (scab, black rot, rust) limits the search to that disease

## Run (from the repository root)
```
pip install -r rag/requirements.txt
python -m rag.src.cli --question "How does apple scab survive the winter?"
python -m rag.src.cli --question "What should I do?" --image leaf.jpg --checkpoint Swin_T.pth
python -m unittest rag.tests.test_rag -v
python -m rag.eval.eval_retrieval
```
Optional: `RAG_BACKEND=embeddings` (needs `sentence-transformers`); `RAG_LLM=gemini` with `GEMINI_API_KEY` (`pip install google-genai`),
or `RAG_LLM=anthropic` with `ANTHROPIC_API_KEY`. `RAG_LLM_MODEL` overrides the model name (Gemini default `gemini-3.8-flash`; older names such as gemini-2.5-flash are retired for new accounts).

## Status and honest limits
- The documents in `data/` are **starter text written for this project** and marked `status: ... verify`. Check them against
  extension publications (see the plan PDF, section 5) before anyone relies on the advice.
- The evaluation set is small and written by the team, so recall / MRR are a smoke test, not a benchmark.
- The Gemini and Anthropic backends were written from the SDK docs but not run (no API key here).
- The default answer generator only selects sentences from the retrieved text. An LLM gives smoother answers but needs the
  sources check described in the plan (faithfulness review).
- Only the text part has been tested end to end here. `classifier.py` was tested with randomly initialised checkpoints, not with
  the trained ones.
