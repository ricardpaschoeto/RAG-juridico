# Legal Evidence RAG

A local-first retrieval-augmented generation (RAG) application for searching and auditing evidence in Portuguese legal case files. It ingests heterogeneous documents, indexes them in a local Chroma vector store, retrieves diverse evidence with maximal marginal relevance (MMR), and can either return the retrieved passages for manual review or generate a structured answer with an OpenAI chat model.

> This is a research/prototype project, not legal advice. Generated answers must always be checked against the cited source documents.

## What this project demonstrates

- End-to-end document intelligence: ingestion, parsing, chunking, embeddings, vector search, evidence retrieval, and a usable Streamlit interface.
- Evidence-oriented RAG design, including an evidence-only mode that returns retrieved passages without calling an LLM.
- Handling of messy real-world sources such as PDFs, Word documents, spreadsheets, HTML, images requiring OCR, and WhatsApp text exports.
- Incremental indexing with a SHA-256 manifest so unchanged files do not need to be processed again.
- Prompt design for legal analysis tasks such as timelines, contradictions, payment evidence, prior-knowledge evidence, and lawyer-oriented summaries.

## Features

- **Multi-format ingestion** for `.txt`, `.md`, `.pdf`, `.docx`, `.csv`, `.xlsx`, `.xls`, `.html`, `.htm`, and common image formats.
- **WhatsApp parsing** that attempts to convert exported conversations into message-level documents with metadata.
- **OCR support** for images through Pillow and Tesseract.
- **Multilingual embeddings** using `intfloat/multilingual-e5-base`, selected for Portuguese-language material.
- **Local vector storage** with Chroma in the `db/` directory.
- **MMR retrieval** (`lambda_mult=0.65`) to balance relevance and diversity among retrieved passages.
- **Two query modes** in Streamlit:
  - evidence-only retrieval for audit and verification;
  - LLM-generated answers grounded in the retrieved evidence and an optional fixed Word context file.
- **Configurable retrieval and generation**: number of evidence passages, OpenAI model, temperature, and answer format.
- **Exportable results** saved from the interface to `exports/`.

## Tech stack

- Python
- Streamlit
- LangChain
- Chroma
- Hugging Face sentence-transformers embeddings
- OpenAI chat models through `langchain-openai`
- PyPDF, python-docx/docx2txt, pandas, openpyxl, BeautifulSoup
- Pillow and pytesseract for OCR
- python-dotenv and tqdm

## Repository structure

```text
.
├── app.py              # Streamlit interface
├── ingest.py           # Document discovery, parsing, chunking, and indexing
├── rag_core.py         # Embeddings, Chroma access, retrieval, prompts, and answers
├── requirements.txt    # Python dependencies
├── contexto/
│   └── contexto_llm.docx  # Optional fixed context loaded by the app
├── manifest.json       # Incremental ingestion manifest
├── documentos/         # Local source documents (gitignored; create locally)
├── db/                 # Local Chroma database (gitignored)
└── exports/            # Generated exports (gitignored)
```

## How to run

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

OCR also requires the Tesseract executable to be installed on the operating system and available on `PATH`.

### 2. Configure the LLM key

Evidence-only search does not call an LLM. For generated answers, create a local `.env` file with your OpenAI API key:

```bash
OPENAI_API_KEY=your_key_here
```

Never commit `.env` or private case documents. Both are excluded by `.gitignore`.

### 3. Add and index documents

Create the local `documentos/` directory and place the files to be indexed inside it:

```bash
mkdir -p documentos
python ingest.py
```

To force reindexing of every supported file:

```bash
python ingest.py --force
```

### 4. Start the interface

```bash
streamlit run app.py
```

## Privacy and limitations

- Source documents and the Chroma index are stored locally, but **LLM generation sends the question, retrieved passages, and fixed context to OpenAI**. Use evidence-only mode when that is not acceptable.
- The repository does not include the private `documentos/` corpus or a prebuilt `db/` index.
- Retrieval quality depends on document quality, OCR accuracy, chunking, and the embedding model; no formal retrieval or answer-quality evaluation is included.
- Dependencies in `requirements.txt` are not pinned, so future package releases may require code adjustments.
- The fixed context in `contexto/contexto_llm.docx` is case-specific and should be replaced or removed for another matter.
- This prototype has no authentication, access-control layer, or production deployment hardening.

## Author

**Ricardo Luiz Moreira Paschoeto** — Machine Learning Engineer focused on Data Analytics for Systems Operations (DASO), predictive analytics, statistical modeling, optimization, digital twins, and model predictive control.

LinkedIn: https://www.linkedin.com/in/ricardo-paschoeto-719a9824/

## License

MIT License. See [LICENSE](LICENSE).
