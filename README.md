# Vector Search Homework
## Overview

In this homework, we explored the fundamentals of semantic search using embeddings and vector databases. The tasks focused on building a vector search system, comparing it with keyword search, and implementing a hybrid search approach.

---
## Objectives

The homework covers the following concepts:

* Generating embeddings with ONNX Embedder
* Computing cosine similarity between vectors
* Chunking large documents for better retrieval
* Building vector search with NumPy
* Using minsearch for vector indexing and retrieval
* Comparing vector search and keyword search
* Implementing Hybrid Search using Reciprocal Rank Fusion (RRF)
---
## Homework Structure

```text
.
├── README.md
├── vector_search-experiments.ipynb
├── ingest.py
├── embedder.py
├── download.py
├── pyproject.toml
└── uv.lock
```

### Files

| File              | Description                                             |
| ----------------- | ------------------------------------------------------- |
| `vector_search-experiments.ipynb`  | Main notebook containing experiments  |
| `ingest.py` | loads documents using load_faq_data function             |
| `embedder.py` | the Embedder class with an encode interface             |
| `download.py` | fetches an ONNX model from HuggingFace             |
| `README.md`       | homework documentation                                   |

---

### Dataset

The knowledge base consists of the lesson pages from the LLM Zoomcamp repository  (https://github.com/DataTalksClub/llm-zoomcamp), using commit: 8c1834d


### Running the Project

Create the environment and install the dependencies:

```python
uv init --no-workspace
uv add onnxruntime tokenizers numpy tqdm minsearch gitsource
uv add --dev huggingface-hub jupyter
```

Download the ONNX model:
```python
uv run python download.py
```
Run the Main notebook containing experiments to reproduce the homework results.

### Technologies Used
* Python
* ONNX Runtime
* NumPy
* minsearch
* tokenizers
* gitsource
* tqdm