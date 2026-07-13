#  Vector Search & Evaluation

> Semantic retrieval pipeline with **Vector Search**, **Keyword Search**, **Hybrid Search (RRF)**, and an evaluation framework using automatically generated ground-truth data.

---

##  Overview

In this homework, we implement a complete semantic retrieval pipeline.
It starts with building a vector search engine using embeddings and extends it with keyword search, hybrid retrieval, and a complete evaluation framework based on automatically generated ground truth data.

The project follows Homework 2 (Vector Search) and Homework 4 (Evaluation) of the LLM Zoomcamp.

---

##  Objectives

The homework covers the following concepts:

- Generating embeddings with ONNX Embedder
- Computing cosine similarity between vectors
- Chunking large documents for better retrieval
- Building vector search with NumPy
- Using minsearch for vector indexing and retrieval
- Comparing vector search and keyword search
- Implementing Hybrid Search using Reciprocal Rank Fusion (RRF)
- Generating ground-truth questions using an LLM
- Evaluating retrieval quality with Hit Rate and Mean Reciprocal Rank (MRR)
- Comparing keyword, vector and hybrid search systems

---

##  Project Structure

```text
.
├── README.md
├── vector_search-experiments.ipynb
├── ingest.py
├── embedder.py
├── download.py
├── evaluation_utils.py
├── rag_helper.py
├── pyproject.toml
├── uv.lock
└── data
    └── ground-truth.csv
```

### Files

| File | Description |
|------|-------------|
| `vector_search-experiments.ipynb` | Main notebook containing experiments |
| `ingest.py` | Loads documents using `load_faq_data()` |
| `embedder.py` | The `Embedder` class with an `encode()` interface |
| `download.py` | Fetches an ONNX model from HuggingFace |
| `evaluation.ipynb` | Generates evaluation metrics and compares retrieval methods |
| `evaluation_utils.py` | Helper functions for structured LLM generation and evaluation |
| `rag_helper.py` | Utility functions used during evaluation |
| `ground-truth.csv` | Ground truth dataset containing generated questions |
| `README.md` | Homework documentation |

---

##  Dataset

The knowledge base consists of the lesson pages from the LLM Zoomcamp repository:

https://github.com/DataTalksClub/llm-zoomcamp

using commit:

`8c1834d`

---

#  Retrieval Pipeline

The project implements three retrieval strategies.

## Keyword Search

A traditional lexical search built with **minsearch**.

---

## Vector Search

Documents are embedded using an ONNX embedding model.

Retrieval is performed by:

- embedding the query
- computing cosine similarity
- returning the nearest document chunks

---

## Hybrid Search

Hybrid retrieval combines:

- Keyword Search
- Vector Search

using **Reciprocal Rank Fusion (RRF)** to improve retrieval quality.

---

#  Evaluation

The second part of the project evaluates the retrieval systems.

## Ground Truth Generation

Ground truth questions are generated using an LLM.

For every lesson page:

- the LLM generates five realistic student questions
- each question is associated with its source lesson
- the resulting dataset is used as evaluation data

---

## Evaluation Metrics

### Hit Rate

Measures whether the correct lesson appears among the retrieved results.

### Mean Reciprocal Rank (MRR)

Rewards retrieval systems that rank the correct lesson closer to the top.

---

## Compared Retrieval Systems

The evaluation compares:

- Keyword Search
- Vector Search
- Hybrid Search (RRF)

Different RRF values can also be tested to determine the optimal fusion parameter.

---

#  Running the Project

Create the environment and install the dependencies:

```bash
uv init --no-workspace
uv add onnxruntime tokenizers numpy tqdm minsearch gitsource
uv add --dev huggingface-hub jupyter
```

Download the ONNX model:

```bash
uv run python download.py
```

## Download evaluation utilities

```bash
PREFIX=https://raw.githubusercontent.com/DataTalksClub/llm-zoomcamp/main

wget ${PREFIX}/01-agentic-rag/code/rag_helper.py
wget ${PREFIX}/04-evaluation/code/evaluation_utils.py
wget ${PREFIX}/cohorts/2026/04-evaluation/ground-truth.csv
```

---

##  Run the notebooks

1. Execute `vector_search-experiments.ipynb`
2. Execute `evaluation.ipynb`

The first notebook builds the retrieval systems.

The second notebook generates evaluation metrics and compares their performance.

---

##  Technologies Used

- Python
- NumPy
- ONNX Runtime
- Tokenizers
- minsearch
- OpenAI API
- Pandas
- Pydantic
- gitsource
- tqdm