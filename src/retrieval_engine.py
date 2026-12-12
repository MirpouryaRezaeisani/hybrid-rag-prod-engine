import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

def tokenize_simple(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

class HybridRetrievalPipeline:
    """Multi-Stage Retrieval Engine: BM25 + Dense BGE + RRF + Cross-Encoder + NLI Guardrail."""
    def __init__(self, bi_encoder_name: str, cross_encoder_name: str, nli_model_name: str | None = None, device: str = "cuda"):
        self.device = device
        self.bi_encoder = SentenceTransformer(bi_encoder_name, device=device)
        self.cross_encoder = CrossEncoder(cross_encoder_name, device=device)
        self.nli_model = CrossEncoder(nli_model_name, device=device) if nli_model_name else None

        self.doc_ids: list[str] = []
        self.doc_texts: list[str] = []
        self.bm25: BM25Okapi | None = None
        self.doc_embeddings: np.ndarray | None = None

    def build_index(self, doc_ids: list[str], doc_texts: list[str]):
        self.doc_ids = doc_ids
        self.doc_texts = doc_texts
        tokenized_corpus = [tokenize_simple(t) for t in doc_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.doc_embeddings = self.bi_encoder.encode(
            doc_texts,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def retrieve_bm25(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize_simple(query))
        top_idx = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in top_idx]

    def retrieve_dense(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        q_emb = self.bi_encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = self.doc_embeddings @ q_emb
        top_idx = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in top_idx]

    def retrieve_hybrid_rrf(self, query: str, pool_k: int = 20, rrf_k: int = 60) -> list[tuple[int, float]]:
        bm25_hits = self.retrieve_bm25(query, top_k=pool_k)
        dense_hits = self.retrieve_dense(query, top_k=pool_k)

        rrf_scores: dict[int, float] = {}
        for rank, (doc_idx, _) in enumerate(bm25_hits, start=1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (rrf_k + rank)
        for rank, (doc_idx, _) in enumerate(dense_hits, start=1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (rrf_k + rank)

        ranked = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:pool_k]

    def rerank_cross_encoder(self, query: str, candidate_indices: list[int], top_k: int = 5) -> list[tuple[int, float]]:
        pairs = [(query, self.doc_texts[idx]) for idx in candidate_indices]
        ce_scores = self.cross_encoder.predict(pairs, show_progress_bar=False)
        scored = sorted(zip(candidate_indices, [float(s) for s in ce_scores]), key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def score_nli_faithfulness(self, claim: str, evidence_text: str) -> dict:
        if self.nli_model is None:
            return {"entailment_prob": 0.0, "contradiction_prob": 0.0, "is_grounded": False}
        logits = self.nli_model.predict([(evidence_text, claim)], show_progress_bar=False)[0]
        e = np.exp(logits - np.max(logits))
        probs = e / np.sum(e)
        entail_prob = round(float(probs[1]), 4)
        contra_prob = round(float(probs[0]), 4)
        return {
            "entailment_prob": entail_prob,
            "contradiction_prob": contra_prob,
            "is_grounded": bool(entail_prob >= 0.55),
        }
