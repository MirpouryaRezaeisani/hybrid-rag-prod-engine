import os
import json
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from app.rag_service import ProductionHybridRAGEngine

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, description="Scientific or domain claim to verify and retrieve evidence for")
    use_cache: bool = Field(default=True, description="Enable semantic similarity caching")

engine: ProductionHybridRAGEngine | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    idx_path = os.getenv("RAG_INDEX_PATH", "index_store/scifact_index.npz")
    cfg_path = os.getenv("RAG_CONFIG_PATH", "configs/rag_prod.yaml")
    mock_flag = os.getenv("RAG_MOCK_MODELS", "false").lower() == "true"
    engine = ProductionHybridRAGEngine(index_path=idx_path, config_path=cfg_path, use_mock_models=mock_flag)
    yield

app = FastAPI(
    title="Hybrid RAG Production Engine",
    description="BM25 + Qdrant Dense + RRF + Cross-Encoder Reranking + DeBERTa-v3 NLI Faithfulness Guardrails & Semantic Cache",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/health")
def health():
    return {"status": "healthy", "indexed_documents": len(engine.doc_ids) if engine else 0}

@app.get("/metrics")
def metrics():
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    lats = np.array(engine.latencies_ms) if engine.latencies_ms else np.array([0.0])
    hit_rate = round(engine.cache_hits / max(engine.total_queries, 1) * 100.0, 2)
    abs_rate = round(engine.abstained_count / max(engine.total_queries, 1) * 100.0, 2)
    return {
        "total_queries": engine.total_queries,
        "semantic_cache_hits": engine.cache_hits,
        "semantic_cache_hit_rate_pct": hit_rate,
        "nli_abstention_rate_pct": abs_rate,
        "p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
    }

@app.post("/query")
def query_rag(req: QueryRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    return engine.query(req.query, use_cache=req.use_cache)

@app.post("/query/stream")
def query_rag_stream(req: QueryRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    result = engine.query(req.query, use_cache=req.use_cache)

    def event_generator():
        meta = {k: v for k, v in result.items() if k != "answer"}
        yield f"event: metadata\ndata: {json.dumps(meta)}\n\n"
        for token in result["answer"].split(" "):
            yield f"event: token\ndata: {json.dumps({'token': token + ' '})}\n\n"
        yield "event: done\ndata: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
