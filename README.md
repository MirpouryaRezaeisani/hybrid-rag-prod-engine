# Hybrid RAG Production Engine: Multi-Stage Retrieval Ablation, Semantic Caching & NLI Guardrails

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20SSE-009688.svg)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/VectorDB-Qdrant-dc244c.svg)](https://qdrant.tech/)
[![Docker Compose](https://img.shields.io/badge/Deploy-Docker%20Compose-2496ED.svg)](docker-compose.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-oriented **Hybrid Retrieval-Augmented Generation (RAG) & Verification Engine** combining rigorous Information Retrieval (IR) ablation studies on **SciFact** ($N = 120$ scientific claims across $1,586$ abstracts) with a containerized **FastAPI + Qdrant** microservice featuring **Cosine Semantic Caching**, **Server-Sent Events (SSE) streaming**, and **DeBERTa-v3 NLI faithfulness guardrails**.

---

## 1. System Architecture

```text
[Incoming Query] ──► [Semantic Cache (Cosine Sim >= 0.92)] ──(Hit: 53.3%)──► [12.88 ms P95 Response]
                              │ (Cache Miss)
                              ▼
         ┌─────────────────────────────────────────┐
         │ Parallel Hybrid Retrieval (Pool K = 20) │
         │  • Sparse: BM25Okapi Lexical Index      │
         │  • Dense: Qdrant + BAAI/bge-small-en    │
         └────────────────────┬────────────────────┘
                              ▼
         [Reciprocal Rank Fusion (RRF, k = 60)]
                              ▼
         [Cross-Encoder Reranker (ms-marco-MiniLM)]
                              ▼
         [DeBERTa-v3 NLI Faithfulness Guardrail] ──► [FastAPI /query & /query/stream (SSE)]
```

---

## 2. Experimental Results & Statistical Analysis

![Hybrid RAG Production Benchmark](assets/hybrid_rag_prod_benchmark.png)

### Table 1: Multi-Stage Retrieval Ablation Study (`SciFact`, $N = 120$ Queries, $1,586$ Abstracts)

| Retrieval Stage | Recall@5 (%) | 95% Bootstrap CI | MRR@5 (%) | nDCG@5 (%) | P50 Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BM25 Sparse` | 80.83 | `[73.33, 87.50]` | 70.96 | 72.27 | **8.25** | **14.71** |
| **`Dense (BGE-Small)`** | **87.50** | `[81.65, 93.33]` | **79.81** | **81.12** | 12.24 | 24.18 |
| `Hybrid (BM25 + BGE RRF)` | 86.67 | `[80.00, 92.50]` | 74.99 | 76.95 | 25.93 | 62.92 |
| `Hybrid RRF + Cross-Encoder` | 84.17 | `[77.50, 90.83]` | 77.60 | 77.96 | 157.23 | 228.66 |

### Table 2: Paired Exact McNemar's Significance Tests (`Recall@5`)

| Comparison (A vs. B) | A-Only Hit ($n_{10}$) | B-Only Hit ($n_{01}$) | Discordant Pairs | Exact $p$-value | Significant ($\alpha=0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BM25_Sparse` vs. `Dense_BGE` | 5 | 13 | 18 | `0.096252` | No |
| `Dense_BGE` vs. `Hybrid_RRF` | 4 | 3 | 7 | `1.000000` | No |
| `Hybrid_RRF` vs. `Reranked` | 7 | 4 | 11 | `0.548828` | No |

### Table 3: Production Semantic Cache & DeBERTa-v3 NLI Guardrail Benchmark

| Metric | Value | Engineering Interpretation |
| :--- | :---: | :--- |
| Simulated Traffic Volume | 120 queries | 60 unique + 60 exact/paraphrased queries |
| **Semantic Cache Hit Rate** | **53.33%** | Captures exact repeats & paraphrased queries ($\cos \ge 0.92$) |
| **Cold Path Latency (P50 / P95)** | `179.26 ms` / `185.10 ms` | Full hybrid retrieval + reranking + NLI check |
| **Cache Hit Latency (P50 / P95)** | **`11.17 ms` / `12.88 ms`** | **93.0% reduction in P95 tail latency (14.4$\times$ speedup)** |
| NLI Mean Entailment (`DeBERTa-v3`) | `0.0768` | Global abstract-level entailment across claim/refute queries |
| NLI Grounded Pass / Abstention Rate | `5.0%` / `95.0%` | Highlights strict document-level vs. sentence-level NLI calibration |

---

## 3. Key Research & Engineering Findings

1. **Dense Bi-Encoder Efficiency vs. Unweighted Fusion Complexity:** On specialized scientific claims (`SciFact`), zero-shot **`BAAI/bge-small-en-v1.5`** achieved the strongest overall retrieval quality (**87.50% Recall@5**, **79.81% MRR@5**, **81.12% nDCG@5**) at just **24.18 ms P95 latency**. Unweighted Reciprocal Rank Fusion (`RRF`) slightly diluted dense rankings (`86.67%` Recall@5) due to weaker lexical BM25 ranks, while a general-domain MS-MARCO cross-encoder improved ranking order over RRF (`MRR@5`: `74.99%` $\rightarrow$ `77.60%`) at a `+165.7 ms` P95 latency cost—demonstrating the importance of domain-aligned rerankers and weighted fusion.
2. **Semantic Caching Cuts Tail Latency by 93.0%:** Adding an embedding-based semantic cache (`cosine similarity >= 0.92`) achieved a **53.33% hit rate** on realistic query traffic with paraphrases, slashing P95 response latency from **185.10 ms** down to **12.88 ms**.
3. **Failure-Mode Analysis of Document-Level NLI Guardrails:** Running `cross-encoder/nli-deberta-v3-small` directly on full multi-sentence scientific abstracts yielded high abstention (`95.0%` at `threshold = 0.55`) because SciFact includes refuting claims and long contexts dilute sentence-level entailment—motivating sentence-level evidence windowing in production verification pipelines.

---

## 4. Quickstart: Multi-Container Docker Compose & FastAPI

### Launch Qdrant + FastAPI Service
```bash
git clone [https://github.com/MirpouryaRezaeisani/hybrid-rag-prod-engine.git](https://github.com/MirpouryaRezaeisani/hybrid-rag-prod-engine.git)
cd hybrid-rag-prod-engine
docker-compose up --build -d

# Check service & Qdrant index status
curl http://localhost:8000/health

# Standard JSON query with NLI grounding & semantic caching
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "Does aspirin inhibit platelet aggregation?", "use_cache": true}'

# Server-Sent Events (SSE) streaming endpoint
curl -N -X POST "http://localhost:8000/query/stream" \
  -H "Content-Type: application/json" \
  -d '{"query": "Does aspirin inhibit platelet aggregation?", "use_cache": true}'
```

### Run Automated Integration Tests
```bash
pip install fastapi uvicorn pydantic numpy pyyaml rank-bm25 qdrant-client pytest httpx
PYTHONPATH=. pytest -v
```
