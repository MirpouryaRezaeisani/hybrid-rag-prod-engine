import os
import re
import time
import json
import yaml
import numpy as np
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer, CrossEncoder

def tokenize_simple(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

class ProductionHybridRAGEngine:
    def __init__(
        self,
        index_path: str = "index_store/scifact_index.npz",
        config_path: str = "configs/rag_prod.yaml",
        use_mock_models: bool = False,
    ):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)

        self.use_mock = use_mock_models
        self.rrf_k = int(self.cfg["retrieval"]["rrf_k"])
        self.pool_k = int(self.cfg["retrieval"]["candidate_pool_k"])
        self.top_k = int(self.cfg["retrieval"]["final_top_k"])
        self.entail_thresh = float(self.cfg["guardrails"]["entailment_threshold"])
        self.cache_sim_thresh = float(self.cfg["guardrails"]["semantic_cache_sim_threshold"])

        data = np.load(index_path, allow_pickle=True)
        self.doc_ids = [str(x) for x in data["doc_ids"].tolist()]
        self.doc_texts = [str(x) for x in data["doc_texts"].tolist()]
        self.doc_embeddings = data["embeddings"].astype(np.float32)

        self.bm25 = BM25Okapi([tokenize_simple(t) for t in self.doc_texts])

        qdrant_url = os.getenv("QDRANT_URL", "")
        self.qdrant = QdrantClient(url=qdrant_url) if qdrant_url else QdrantClient(":memory:")
        self.collection_name = "scifact_hybrid_docs"
        dim = self.doc_embeddings.shape[1]

        if not self.qdrant.collection_exists(self.collection_name):
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            points = [
                PointStruct(id=i, vector=self.doc_embeddings[i].tolist(), payload={"doc_id": self.doc_ids[i], "text": self.doc_texts[i]})
                for i in range(len(self.doc_ids))
            ]
            self.qdrant.upsert(collection_name=self.collection_name, points=points)

        if not self.use_mock:
            self.bi_encoder = SentenceTransformer(self.cfg["models"]["bi_encoder"], device="cpu")
            self.cross_encoder = CrossEncoder(self.cfg["models"]["cross_encoder"], device="cpu")
            self.nli_model = CrossEncoder(self.cfg["models"]["nli_verifier"], device="cpu")
        else:
            self.bi_encoder = None
            self.cross_encoder = None
            self.nli_model = None

        self.cache_vectors: list[np.ndarray] = []
        self.cache_entries: list[dict] = []
        self.total_queries = 0
        self.cache_hits = 0
        self.abstained_count = 0
        self.latencies_ms: list[float] = []

    def _encode_query(self, query: str) -> np.ndarray:
        if self.use_mock:
            rng = np.random.default_rng(abs(hash(query)) % (2**32))
            v = rng.normal(size=(self.doc_embeddings.shape[1],)).astype(np.float32)
            return v / (np.linalg.norm(v) + 1e-12)
        return self.bi_encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)

    def _rerank(self, query: str, candidate_indices: list[int], top_k: int) -> list[tuple[int, float]]:
        if self.use_mock:
            return [(idx, round(1.0 / (rank + 1), 4)) for rank, idx in enumerate(candidate_indices[:top_k])]
        pairs = [(query, self.doc_texts[idx]) for idx in candidate_indices]
        scores = self.cross_encoder.predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(candidate_indices, [float(s) for s in scores]), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def _verify_nli(self, claim: str, evidence: str) -> dict:
        if self.use_mock:
            overlap = len(set(tokenize_simple(claim)) & set(tokenize_simple(evidence)))
            prob = round(min(0.95, 0.45 + 0.1 * overlap), 4)
            return {"entailment_prob": prob, "is_grounded": bool(prob >= self.entail_thresh)}
        logits = self.nli_model.predict([(evidence, claim)], show_progress_bar=False)[0]
        e = np.exp(logits - np.max(logits))
        probs = e / np.sum(e)
        entail_prob = round(float(probs[1]), 4)
        return {"entailment_prob": entail_prob, "is_grounded": bool(entail_prob >= self.entail_thresh)}

    def query(self, question: str, use_cache: bool = True) -> dict:
        t0 = time.perf_counter()
        self.total_queries += 1
        q_emb = self._encode_query(question)

        if use_cache and self.cache_vectors:
            sims = np.vstack(self.cache_vectors) @ q_emb
            best_idx = int(np.argmax(sims))
            if float(sims[best_idx]) >= self.cache_sim_thresh:
                self.cache_hits += 1
                cached_resp = dict(self.cache_entries[best_idx])
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self.latencies_ms.append(lat_ms)
                cached_resp["cache_hit"] = True
                cached_resp["cache_similarity"] = round(float(sims[best_idx]), 4)
                cached_resp["latency_ms"] = lat_ms
                return cached_resp

        bm25_scores = self.bm25.get_scores(tokenize_simple(question))
        bm25_top = np.argsort(-bm25_scores)[: self.pool_k].tolist()

        qdrant_hits = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=q_emb.tolist(),
            limit=self.pool_k,
        ).points
        dense_top = [int(pt.id) for pt in qdrant_hits]

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_top, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, idx in enumerate(dense_top, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)

        fused_candidates = [idx for idx, _ in sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[: self.pool_k]]

        reranked = self._rerank(question, fused_candidates, top_k=self.top_k)
        retrieved_docs = [
            {
                "rank": r + 1,
                "doc_id": self.doc_ids[idx],
                "rerank_score": round(score, 4),
                "snippet": self.doc_texts[idx][:320],
            }
            for r, (idx, score) in enumerate(reranked)
        ]

        top_evidence = self.doc_texts[reranked[0][0]]
        nli_check = self._verify_nli(question, top_evidence)
        abstained = not nli_check["is_grounded"]
        if abstained:
            self.abstained_count += 1
            synthesized_answer = (
                "ABSTAINED (Insufficient NLI Grounding): Top retrieved scientific evidence did not meet "
                f"the entailment threshold ({nli_check['entailment_prob']} < {self.entail_thresh})."
            )
        else:
            synthesized_answer = f"Verified Grounded Evidence [{retrieved_docs[0]['doc_id']}]: {top_evidence[:360]}"

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.latencies_ms.append(lat_ms)

        response = {
            "query": question,
            "answer": synthesized_answer,
            "grounded": nli_check["is_grounded"],
            "nli_entailment_prob": nli_check["entailment_prob"],
            "cache_hit": False,
            "cache_similarity": 0.0,
            "latency_ms": lat_ms,
            "retrieved_evidence": retrieved_docs,
        }

        if use_cache:
            self.cache_vectors.append(q_emb)
            self.cache_entries.append(dict(response))

        return response
