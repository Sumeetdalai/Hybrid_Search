# Hybrid_Search 🔍

**A Hybrid Retrieval-Augmented Generation (RAG) System for Intelligent PDF Search**

Hybrid_Search is an AI-powered document question-answering project that extends a traditional PDF-based RAG pipeline by combining semantic search and keyword-based retrieval.

The objective is to improve document retrieval by capturing both contextual meaning and exact keyword matches, helping the system retrieve more relevant information before generating an answer.

## 🚀 Project Overview

Traditional RAG systems often rely primarily on vector similarity search. While effective at understanding semantic meaning, they can sometimes miss exact technical terms, identifiers, or specific phrases.

This project explores **Hybrid Retrieval**, combining:

- **Dense Retrieval:** Semantic search using vector embeddings.
- **Sparse Retrieval:** Keyword-based search using BM25.
- **Hybrid Search:** Combining results from both retrieval methods.
- **Reranking:** Reordering retrieved results based on relevance.
- **RAG Generation:** Using retrieved context to generate grounded answers.

## 🏗️ System Architecture

```text
             PDF Documents
                   |
                   v
             PDF Extraction
                   |
                   v
              Text Chunking
                   |
             +-----+-----+
             |           |
             v           v
       Dense Retrieval  BM25 Search
             |           |
             v           v
        Vector Search  Keyword Search
             |           |
             +-----+-----+
                   |
                   v
             Hybrid Search
                   |
                   v
                Reranker
                   |
                   v
           Relevant Context
                   |
                   v
              LLM Generator
                   |
                   v
             Final Answer
```

## 🧰 Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Document Processing | PyMuPDF |
| Semantic Embeddings | Sentence Transformers |
| Vector Retrieval | FAISS |
| Keyword Retrieval | BM25 |
| RAG Framework | Custom Python pipeline |
| Generation | LLM integration |
| Evaluation | Retrieval and RAG evaluation scripts |

## 📂 Project Structure

```text
Hybrid_Search/
│
├── PDF_Expert/
│   ├── Documents/
│   │
│   ├── src/
│   │   ├── pdf_loader.py
│   │   ├── text_chunker.py
│   │   ├── embedder.py
│   │   ├── vector_store.py
│   │   ├── retriever.py
│   │   ├── bm25_search.py
│   │   ├── hybrid_search.py
│   │   ├── hybrid_rag.py
│   │   ├── reranker.py
│   │   └── generator.py
│   │
│   ├── test_bm25.py
│   ├── test_hybrid.py
│   ├── test_hybrid_rag.py
│   ├── test_evaluation.py
│   ├── test_pipeline.py
│   └── test_rag.py
│
├── .gitignore
└── README.md
```

## ⚙️ Core Components

### 1. PDF Processing
Extracts text from PDF documents and prepares it for indexing.

### 2. Text Chunking
Splits extracted documents into smaller chunks to improve retrieval efficiency and preserve relevant context.

### 3. Dense Retrieval
Converts text chunks into vector embeddings and retrieves semantically similar content.

### 4. BM25 Retrieval
Uses keyword-based ranking to identify relevant chunks based on query terms.

### 5. Hybrid Search
Combines semantic and keyword retrieval to improve the quality of retrieved results.

### 6. Reranking
Re-evaluates retrieved passages and prioritizes the most relevant context for answer generation.

### 7. RAG Generation
Uses the selected document context to generate responses to user queries.

## 🧪 Evaluation

The project includes separate testing modules for:

- BM25 retrieval.
- Hybrid retrieval.
- End-to-end Hybrid RAG.
- Retrieval and answer evaluation.
- Existing RAG pipeline comparison.

The goal is to evaluate whether combining retrieval strategies improves the relevance and quality of generated answers compared with traditional vector-based retrieval.

## 🛠️ Installation & Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Hybrid_Search/PDF_Expert
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

*Note: Add a requirements.txt containing the project's actual Python dependencies before using this command.*

### 4. Configure environment variables

Create a `.env` file and configure the required LLM settings.

Never commit API keys or credentials.

### 5. Add PDF documents

Place your PDF files inside:

```text
Documents/
```

### 6. Run the pipeline

Use the relevant test or entry-point script after configuring the project dependencies and LLM.

## 🎯 Project Goals

- Improve retrieval quality through hybrid search.
- Reduce dependency on semantic similarity alone.
- Improve contextual relevance through reranking.
- Evaluate retrieval performance against a traditional RAG baseline.
- Build a modular and extensible document intelligence pipeline.

## 🔮 Future Improvements

- Reciprocal Rank Fusion (RRF) for combining retrieval results.
- Advanced cross-encoder reranking.
- Query expansion and query rewriting.
- Retrieval evaluation using Recall@K, Precision@K and MRR.
- Support for PPT and additional document formats.
- Live data integration.
- Multimodal document retrieval.
- Deployment through an interactive web interface.

## 👨‍💻 Author

**Sumeet Dalai**


GitHub: [Sumeetdalai](https://github.com/Sumeetdalai)


