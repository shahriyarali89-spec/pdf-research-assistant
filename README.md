# 📄 PDF Research Assistant

A Retrieval-Augmented Generation (RAG) application that enables users to explore research papers through natural language questions and receive context-aware answers with page-level citations.

The project uses the research paper **Attention Is All You Need** to demonstrate document ingestion, text chunking, vector embeddings, semantic retrieval, and LLM-based answer generation through an interactive Streamlit interface.

## Features

- PDF text extraction with page-level metadata.
- Recursive text chunking with overlapping context.
- Semantic search using vector embeddings.
- Persistent vector storage using ChromaDB.
- Distance-based filtering to improve retrieval relevance.
- Dedicated retrieval strategy for paper overview questions.
- Context-grounded answer generation with page-level citations.
- Handling of questions with insufficient supporting context.
- Interactive Streamlit interface with example questions.
- Pre-generated vector database for immediate retrieval setup.

## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| RAG Framework | LangChain |
| PDF Processing | PyMuPDF |
| Text Chunking | RecursiveCharacterTextSplitter |
| Embedding Model | gemini-embedding-001 |
| Vector Database | ChromaDB |
| Chat Model | Gemini 3.1 Flash Lite |
| API Provider | FreeLLMAPI |
| Alternative LLM | GPT-OSS-20B via Hugging Face |
| Frontend | Streamlit |
| Environment Management | python-dotenv |

## RAG Architecture

### Document Ingestion Pipeline

```text
Research Paper (PDF)
        ↓
PDF Text Extraction
        ↓
Recursive Text Chunking
        ↓
Vector Embedding Generation
        ↓
ChromaDB Vector Storage
```

### Question Answering Pipeline

```text
User Question
        ↓
Question Type Detection
        ↓
 ┌──────────────────┬──────────────────┐
 │ Overview Query   │ Specific Query   │
 │                  │                  │
 │ Opening Pages    │ Semantic Search  │
 │ Retrieval        │        ↓         │
 │                  │ Distance Filter  │
 └──────────────────┴──────────────────┘
        ↓
Context Construction
        ↓
LLM Answer Generation
        ↓
Answer with Page-Level Citations
```

## Retrieval Configuration

| Parameter | Value |
|---|---|
| Chunk Size | 800 characters |
| Chunk Overlap | 150 characters |
| Retrieval Top-K | 4 |
| Maximum Distance Threshold | 0.65 |
| Overview Context | First 2 pages |
| Collection Name | attention_paper |
| LLM Temperature | 0 |

Specific questions use semantic similarity search followed by distance-based filtering. Broad overview questions retrieve stored content from the opening pages directly.

## Project Structure

```text
PDF-Research-Assistant/
│
├── data/
│   ├── chroma/              # Pre-generated vector database
│   └── pdfs/                # Research paper directory
│
├── src/
│   ├── app.py               # Streamlit interface
│   ├── ingestion.py         # PDF text extraction
│   ├── chunking.py          # Document chunking
│   ├── vectorstore.py       # Embedding and vector storage
│   ├── retrieval.py         # Semantic retrieval and filtering
│   ├── qa.py                # RAG answer generation
│   └── test.py              # API and model testing
│
├── .env.example             # Environment configuration template
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/shahriyarali89-spec/pdf-research-assistant.git
cd pdf-research-assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and add your API credentials:

```env
FREELLMAPI_API_KEY=your_api_key
FREELLMAPI_BASE_URL=your_api_base_url
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
```

Ensure that your FreeLLMAPI server is running and configured with the required embedding and chat models.

### 5. Run the application

From the project root directory, execute:

```bash
streamlit run src/app.py
```

Open the local URL displayed in the terminal to access the application.

## Vector Database

The repository includes a pre-generated ChromaDB vector database containing document embeddings, extracted text chunks, and page-level metadata.

Users do not need to regenerate the document embeddings before running the application.

However, API access is still required for query embedding generation and LLM-based answer generation.

### Rebuilding the Vector Database (Optional)

Download the research paper from:

https://arxiv.org/pdf/1706.03762

Save it as:

```text
data/pdfs/attention_is_all_you_need.pdf
```

After backing up and removing the existing Chroma database, execute:

```bash
python src/vectorstore.py
```

Avoid running the ingestion script repeatedly against the existing collection, as this may generate duplicate document entries.

## Example Questions

- What is the paper about?
- What problem does the paper address?
- How does multi-head attention work?
- Why does the model use positional encoding?
- How many attention heads are used?
- How does self-attention differ from recurrent layers?
- What hardware was used for training the Transformer?

## Grounded Answer Generation

The application uses a structured prompt that instructs the LLM to:

- Answer questions using only the retrieved context.
- Provide page-level citations for factual claims.
- Preserve technical terminology and numerical values.
- Avoid unsupported claims and fabricated citations.
- Clearly indicate when sufficient information is unavailable.

## Limitations

- Currently designed around a single research paper.
- Retrieval quality depends on the embedding model and distance threshold.
- PDF extraction is primarily text-based.
- Tables, figures, and mathematical equations may not be fully captured during text extraction.
- Requires access to external embedding and chat model APIs.
- Generated answers and citations may require manual verification.

## Future Improvements

- Support for multiple research papers.
- Dynamic PDF upload and ingestion.
- Hybrid retrieval using semantic search and BM25.
- Cross-encoder reranking.
- Improved extraction of tables and mathematical equations.
- Automated RAG evaluation using retrieval and generation metrics.

## Research Paper Reference

**Attention Is All You Need**

Vaswani et al., 2017.

arXiv: https://arxiv.org/abs/1706.03762

## Author

**Shahriyar Ali**

GitHub: https://github.com/shahriyarali89-spec

---

Built as a hands-on Generative AI project demonstrating document processing, semantic retrieval, vector databases, and Retrieval-Augmented Generation.