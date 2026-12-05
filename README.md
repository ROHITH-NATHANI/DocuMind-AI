# DocuMind AI
Retrieval-Augmented Document Intelligence System

A local Streamlit application for document question answering, OCR, table extraction, hybrid retrieval and evidence citations. Groq and Gemini are interchangeable generation providers. Extractive mode works without API keys after local models have downloaded.

## Quick start (Windows / Antigravity IDE)
1. Extract the ZIP, open the DocuMind-AI folder in Antigravity IDE and open its terminal.
2. Install Python 3.11 or 3.12 (recommended for ML dependencies).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
```
3. Edit `.env` locally, enter fresh Groq and Gemini credentials, and save. Alternatively use the password input in the sidebar. Do not commit credentials.
4. Run:
```powershell
.venv\Scripts\python -m streamlit run app.py
```
On Linux/macOS use `python3.11 -m venv .venv`, `source .venv/bin/activate`, `pip install -r requirements.txt`, `cp .env.example .env`, `streamlit run app.py`.

Upload `data/sample.txt`, click Build document index, select Extractive or a configured LLM and ask about attendance. The sample is fictional. Ask for a summary using the same question input (only retrieved passages are summarized, not necessarily the entire document).

## Architecture
Document -> Docling OCR/layout/table parsing -> LlamaIndex sentence chunks -> BGE-M3 embeddings -> local in-memory Qdrant + BM25 -> reciprocal rank fusion -> optional BGE cross-encoder -> Groq/Gemini -> answer and evidence.

## Six phases
1. Ingestion: `src/ingest.py`, PDF/DOCX/TXT/images, source metadata; OCR and table extraction via Docling.
2. Optional ML: `src/train_classifier.py`, TF-IDF + NB/LR/SVM, cross-validation selection and held-out reports. This news-topic classifier is a separate NLP experiment, not a production invoice classifier.
3. Retrieval: `src/retrieval.py`, Qdrant dense vectors, BM25, RRF.
4. Generation: `src/generation.py`, dual API providers and numeric citation checks.
5. Evaluation: SQuAD retrieval benchmark and optional RAGAS judge evaluation.
6. App: `app.py`, Streamlit session-specific index, evidence display, tests and CI.

## Experiments
Run from repository root with the virtual environment active:
```bash
python -m pytest -q
python -m src.train_classifier
python -m evaluation.benchmark --passages 50 --questions 30 --k 5
python -m evaluation.ragas_eval evaluation/example.jsonl
```
The last command requires a valid Groq key and a judge model compatible with structured outputs. The example is a smoke-test fixture, not a measured end-to-end result. Replace it with actual saved answers and contexts for meaningful scores. SQuAD is downloaded at runtime from its official dataset site; the benchmark uses a small deterministic subset and one annotated relevant passage per question. Other passages may also be relevant. No reported scores are precomputed or fabricated.

## Models and resources
BGE-M3 and BGE reranker are downloaded from Hugging Face on first use; expect substantial disk/RAM and slower CPU inference. Configure smaller compatible SentenceTransformer/CrossEncoder models in `.env` for low-resource machines. Qdrant runs in memory without Docker. It is rebuilt after a session ends. LLM model IDs are configurable because providers may change availability. No LLM fine-tuning is included. PyTorch is used transitively by the pretrained models.

## Security and limitations
Never commit `.env`. Rotate any previously exposed keys. Retrieved document text is sent to the selected cloud provider when generation is requested. Treat uploaded documents as untrusted. Prompt constraints and citation-ID checks do not establish factual correctness or fully prevent prompt injection. Page numbers are provided only when parser provenance exists. OCR accuracy varies; images are processed via OCR/layout, not open-ended visual reasoning. The default Docling pipeline is used, not a separate vision-language model. Session storage is in-memory; this is a single-user learning project, not a production multi-tenant service. No live API calls or heavyweight dependency integration tests were performed in the packaging environment. Seven lightweight unit tests passed there. Dependency ranges are not a fully resolved lockfile.

## Deployment
For a private local demo use the quick start. To deploy on Streamlit Community Cloud, push source (without `.env`) to GitHub, select `app.py`, choose Python 3.11/3.12, and configure credentials securely in the hosting environment. Large local models may exceed free host memory; use a suitably provisioned VM if needed. Cloud deployment has not been tested.

## References
- Docling: https://docling-project.github.io/docling/
- Qdrant: https://qdrant.tech/documentation/
- BGE-M3: https://huggingface.co/BAAI/bge-m3
- Groq: https://console.groq.com/docs/models
- Gemini: https://ai.google.dev/gemini-api/docs
- RAGAS: https://docs.ragas.io/
- SQuAD: https://rajpurkar.github.io/SQuAD-explorer/
