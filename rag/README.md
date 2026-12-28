# PlantCare Advisor (CNN + Grad-CAM + RAG, all plants)

Any crop: the photo classifier knows 89 PlantWild classes (34 plants). Documents in `rag/docs/` are retrieved when they apply (currently apple); for every other plant, or when the documents do not cover a question, the language model answers in the same voice, with no source label.

Prototype for the dissertation *An Intelligent Crop Disease Detection and Farmer Advisory System using CNN and RAG based LLM*
(Chandra Shekhar Mohanta, MSc Artificial Intelligence, Dublin Business School).

## Pipeline (same as the dissertation, Chapter 2)
```
leaf photo -> ConvNeXt-Tiny (PlantWild, 89 classes) -> Grad-CAM heatmap + top-3 guesses
                                   |
farmer question ---> PlantAdvisor: guardrails -> retrieval over trusted documents -> answer writer (Gemini) -> streamed plain text + sources
```
1. **Classifier.** `rag/src/classifier.py` loads the notebook's `ConvNeXt_Tiny__with_best` weights (plain `state_dict`, loaded with
   `weights_only=True`), the same Dropout(0.3)+Linear head, and the same preprocessing (`ImageOps.fit` 256, centre crop 224).
   Class names: `rag/data/plantwild_classes.json` (89 folders of PlantWild, sorted as in the notebook).
2. **Grad-CAM** on the last ConvNeXt feature map (same code as notebook Part 3.8); a short text summary goes into the prompt.
3. **Retrieval.** Reference PDFs in `rag/docs/` (extension services) and starter notes in `rag/data/` are cut into chunks and searched
   with tf-idf (or embeddings). A confident apple label narrows the search to that disease.
4. **Grounded answer.** The writer only sees the retrieved passages and must cite them as [1], [2]. Output is plain text, streamed.
5. **Guardrails.** Dose / product requests are refused; confidence below `RAG_CONF_THRESHOLD` (default 0.5) adds an uncertainty note
   and the label is not used to filter; non-apple predictions get a "not an apple leaf" reply; nothing relevant found -> says so.

## Chat
Both pages (`streamlit run rag/streamlit_app.py`, `python -m rag.app`) are multi-turn chats like ChatGPT: answers stream in as plain text,
the last messages are sent with every question, short follow-ups ("and how do I prevent it?") reuse the earlier question and disease for
retrieval, an uploaded photo is classified once and its result stays in the conversation, and "New chat" clears everything.

## Evaluation (dissertation RQ1, chatbot half)
- `python -m rag.eval.eval_retrieval` : recall@k and MRR on 24 questions.
- `python -m rag.eval.compare_rag_vs_plain --n 10` : RAG answer vs plain LLM answer on the same questions, scored for
  **faithfulness** (claims supported by the retrieved trusted documents) and **answer relevancy** with an LLM judge (RAGAS definitions,
  light re-implementation). Results are written to `rag/eval/results/`.
- `python -m unittest rag.tests.test_rag -v` : retrieval, guardrails and label-mapping tests.

## Run
```
pip install -r rag/requirements.txt
cp .env.example .env            # then put your GEMINI_API_KEY in .env (never commit .env)
# put the notebook weights at rag/checkpoints/convnext_tiny_plantwild.pth  (see below)
python -m rag.scripts.download_docs        # reference PDFs (see rag/docs/SOURCES.md)
streamlit run rag/streamlit_app.py         # or: python -m rag.app  -> http://localhost:8000
```
Photo upload appears when `RAG_CHECKPOINT` points to an existing file. The weights (112 MB) are **not** in git. The file
`ConvNeXt_Tiny__with_best.zip` from Kaggle is already a PyTorch checkpoint: copy it to `rag/checkpoints/convnext_tiny_plantwild.pth`.

## Limits (be honest in the report)
- The checkpoint is notebook "Part 7, E1": ConvNeXt-Tiny, 30 epochs, stochastic depth 0.1, best epoch by validation F1
  (72.7% test accuracy on PlantWild, one seed). It is not the stochastic-depth-0.5 model of Part 9 (72.7% +- 0.2 over 3 seeds).
- PlantWild photos are field photos. Clean lab photos (e.g. PlantVillage) are out of distribution and are often misclassified.
- The advisor has documents about apple scab, black rot and cedar apple rust only. "Apple mosaic virus" is recognised by the
  classifier but has no document yet; other crops are refused.
- The retrieval documents in `rag/data/` are starter notes; check them against extension publications before relying on them.
- The judge in `compare_rag_vs_plain.py` is an LLM, so its scores are indicative only. Faithfulness is measured against the retrieved
  trusted documents, so a plain answer that is true but not in those documents also counts as unsupported; relevancy saturates at 1.0
  for both systems. First run (10 questions, gemini-3.8-flash): RAG faithfulness 0.95 vs plain 0.27.
