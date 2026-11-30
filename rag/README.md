# RAG Module

Retrieval-Augmented Generation for apple leaf disease explanations (see `Apple_Disease_GradCAM_RAG_Chatbot_Plan.pdf`).

Planned flow: classifier prediction + Grad-CAM -> retrieve disease knowledge -> LLM generates explanation / chatbot answer.

## Layout
- `data/`  – source knowledge documents (disease descriptions, treatments)
- `src/`   – ingestion, retrieval, and chatbot code
- `requirements.txt` – dependencies
