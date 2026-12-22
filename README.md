# DocuMind AI — RAG PDF Question Answering with ChromaDB

## Four submission deliverables
1. `src/` and `app.py` — complete Python source code.
2. `dataset/` — sample knowledge-base dataset in CSV format (plus sample document text).
3. `requirements.txt` — Python dependencies.
4. `Project_Report.pdf` — editable project report source is also provided as DOCX.

## Features
- Upload multiple text-based PDF documents.
- Extract page-level text and retain filename/page metadata.
- Split text using RecursiveCharacterTextSplitter.
- Generate embeddings locally using Sentence Transformers.
- Store and retrieve vectors using persistent ChromaDB (FAISS is not used).
- Generate grounded answers using Google Gemini API.
- Display source filenames and page numbers.

## Architecture
PDF Upload → PyMuPDF Text Extraction → Recursive Chunking → Sentence Transformer Embeddings → ChromaDB → Semantic Retrieval → Gemini LLM → Answer + Source Pages

## Requirements
- Python 3.10 or 3.11 recommended.
- 16 GB RAM recommended (8 GB may work for small PDFs).
- Internet for package/model download and Gemini API.
- Google Gemini API key with available quota.

## Windows setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```
Edit `.env` and paste your own Gemini API key.

## macOS / Linux setup
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```
Edit `.env` and paste your own Gemini API key.

## Run
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Get a Gemini API key
Visit https://aistudio.google.com/apikey and create an API key.
Free-tier access, model availability and request limits depend on account/project eligibility and may change. Check Google AI Studio for current quota and supported model names.

## Notes
- Do not commit `.env` or expose your API key.
- Embeddings and vector retrieval run locally. Retrieved passages are sent to Gemini for answer generation.
- Do not upload confidential or sensitive documents to a free API tier.
- Scanned PDFs need OCR; the current version handles text-based PDFs.
- ChromaDB persists locally in `./chroma_db`.
- The app creates a new collection for each indexing session. For a production version, add collection management and cleanup.
- Verify important answers against the displayed source pages.
- The sample dataset is illustrative and is not used as a pretrained model.

## Evaluation
Prepare your own question set and record retrieval relevance, citation correctness, faithfulness, and response latency. The report deliberately contains placeholders for actual measured results; do not claim unmeasured accuracy.
