import numpy as np
from fastapi.testclient import TestClient
from app.main import app

def test_hybrid_rag_endpoints_and_semantic_cache(tmp_path, monkeypatch):
    idx_file = tmp_path / "mini_index.npz"
    doc_ids = np.array(["doc_1", "doc_2", "doc_3"])
    doc_texts = np.array([
        "Aspirin inhibits platelet aggregation via irreversible COX-1 acetylation.",
        "CRISPR-Cas9 enables targeted genome editing in mammalian cells.",
        "Metformin reduces hepatic glucose production in type 2 diabetes."
    ])
    rng = np.random.default_rng(42)
    embs = rng.normal(size=(3, 16)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    np.savez(idx_file, doc_ids=doc_ids, doc_texts=doc_texts, embeddings=embs)

    monkeypatch.setenv("RAG_INDEX_PATH", str(idx_file))
    monkeypatch.setenv("RAG_CONFIG_PATH", "configs/rag_prod.yaml")
    monkeypatch.setenv("RAG_MOCK_MODELS", "true")

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["indexed_documents"] == 3

        q_payload = {"query": "Does aspirin inhibit platelet aggregation?", "use_cache": True}
        r1 = client.post("/query", json=q_payload)
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["cache_hit"] is False
        assert len(b1["retrieved_evidence"]) == 3
        assert "nli_entailment_prob" in b1

        r2 = client.post("/query", json=q_payload)
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["cache_hit"] is True
        assert b2["cache_similarity"] >= 0.99

        r_stream = client.post("/query/stream", json={"query": "How does CRISPR-Cas9 work?", "use_cache": False})
        assert r_stream.status_code == 200
        assert "event: metadata" in r_stream.text
        assert "event: done" in r_stream.text

        r_met = client.get("/metrics")
        assert r_met.status_code == 200
        assert r_met.json()["semantic_cache_hits"] == 1
