import json
import time
import yaml
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from scipy.stats import binomtest
from src.retrieval_engine import HybridRetrievalPipeline

def bootstrap_ci(arr, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(arr, dtype=float)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(arr.mean()), 2), round(float(lo), 2), round(float(hi), 2)

def mcnemar_exact(hit_a, hit_b):
    a = np.asarray(hit_a, dtype=bool)
    b = np.asarray(hit_b, dtype=bool)
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    disc = n10 + n01
    pval = float(binomtest(n10, disc, 0.5).pvalue) if disc > 0 else 1.0
    return {"a_only": n10, "b_only": n01, "discordant": disc, "p_value": round(pval, 6), "significant_0_05": bool(pval < 0.05)}

def compute_ir_metrics(ranked_doc_ids: list[str], gold_doc_ids: set[str], k: int = 5):
    top_k = ranked_doc_ids[:k]
    hits = [1 if d in gold_doc_ids else 0 for d in top_k]
    recall_at_k = 100.0 if sum(hits) > 0 else 0.0

    rr = 0.0
    for rank, d in enumerate(top_k, start=1):
        if d in gold_doc_ids:
            rr = 1.0 / rank
            break

    dcg = sum(h / np.log2(rank + 1) for rank, h in enumerate(hits, start=1))
    ideal_hits = [1] * min(len(gold_doc_ids), k)
    idcg = sum(h / np.log2(rank + 1) for rank, h in enumerate(ideal_hits, start=1))
    ndcg = (dcg / idcg * 100.0) if idcg > 0 else 0.0
    return recall_at_k, rr * 100.0, ndcg

def main():
    with open("configs/rag_prod.yaml") as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading SciFact corpus & scientific claims...", flush=True)
    corpus_ds = load_dataset("mteb/scifact", "corpus", split="corpus")
    queries_ds = load_dataset("mteb/scifact", "queries", split="queries")
    qrels_ds = load_dataset("mteb/scifact", "default", split="test")

    qrels_map: dict[str, set[str]] = {}
    for row in qrels_ds:
        if row["score"] > 0:
            qid = str(row["query-id"])
            qrels_map.setdefault(qid, set()).add(str(row["corpus-id"]))

    query_lookup = {str(r["_id"]): r["text"] for r in queries_ds}
    eval_qids = [qid for qid in sorted(qrels_map.keys()) if qid in query_lookup][:cfg["retrieval"]["num_queries"]]

    gold_all = set().union(*(qrels_map[q] for q in eval_qids))
    doc_ids, doc_texts = [], []
    for row in corpus_ds:
        did = str(row["_id"])
        txt = f"{row.get('title', '')}. {row['text']}".strip()
        if did in gold_all or len(doc_ids) < 1500:
            doc_ids.append(did)
            doc_texts.append(txt)

    print(f"Indexed {len(doc_ids)} scientific abstracts | Evaluating {len(eval_qids)} verified queries", flush=True)
    engine = HybridRetrievalPipeline(
        bi_encoder_name=cfg["models"]["bi_encoder"],
        cross_encoder_name=cfg["models"]["cross_encoder"],
        nli_model_name=cfg["models"]["nli_verifier"],
        device=device,
    )
    engine.build_index(doc_ids, doc_texts)

    np.savez_compressed("index_store/scifact_index.npz", doc_ids=np.array(doc_ids), doc_texts=np.array(doc_texts), embeddings=engine.doc_embeddings)

    modes = ["bm25_sparse", "dense_bge", "hybrid_rrf", "hybrid_rrf_rerank"]
    records = {m: {"recall5": [], "mrr5": [], "ndcg5": [], "latency_ms": [], "nli_entail": []} for m in modes}

    pool_k = cfg["retrieval"]["candidate_pool_k"]
    top_k = cfg["retrieval"]["final_top_k"]

    for qid in eval_qids:
        q_text = query_lookup[qid]
        gold_set = qrels_map[qid]

        t0 = time.perf_counter()
        bm25_res = engine.retrieve_bm25(q_text, top_k=pool_k)
        lat_bm25 = (time.perf_counter() - t0) * 1000.0
        r5, m5, n5 = compute_ir_metrics([doc_ids[i] for i, _ in bm25_res[:top_k]], gold_set, k=top_k)
        records["bm25_sparse"]["recall5"].append(r5)
        records["bm25_sparse"]["mrr5"].append(m5)
        records["bm25_sparse"]["ndcg5"].append(n5)
        records["bm25_sparse"]["latency_ms"].append(lat_bm25)

        t0 = time.perf_counter()
        dense_res = engine.retrieve_dense(q_text, top_k=pool_k)
        lat_dense = (time.perf_counter() - t0) * 1000.0
        r5, m5, n5 = compute_ir_metrics([doc_ids[i] for i, _ in dense_res[:top_k]], gold_set, k=top_k)
        records["dense_bge"]["recall5"].append(r5)
        records["dense_bge"]["mrr5"].append(m5)
        records["dense_bge"]["ndcg5"].append(n5)
        records["dense_bge"]["latency_ms"].append(lat_dense)

        t0 = time.perf_counter()
        rrf_res = engine.retrieve_hybrid_rrf(q_text, pool_k=pool_k, rrf_k=cfg["retrieval"]["rrf_k"])
        lat_rrf = (time.perf_counter() - t0) * 1000.0
        r5, m5, n5 = compute_ir_metrics([doc_ids[i] for i, _ in rrf_res[:top_k]], gold_set, k=top_k)
        records["hybrid_rrf"]["recall5"].append(r5)
        records["hybrid_rrf"]["mrr5"].append(m5)
        records["hybrid_rrf"]["ndcg5"].append(n5)
        records["hybrid_rrf"]["latency_ms"].append(lat_rrf)

        t0 = time.perf_counter()
        reranked = engine.rerank_cross_encoder(q_text, [i for i, _ in rrf_res], top_k=top_k)
        lat_rerank = lat_rrf + (time.perf_counter() - t0) * 1000.0
        r5, m5, n5 = compute_ir_metrics([doc_ids[i] for i, _ in reranked], gold_set, k=top_k)
        top_evidence = doc_texts[reranked[0][0]]
        nli_res = engine.score_nli_faithfulness(q_text, top_evidence)
        records["hybrid_rrf_rerank"]["recall5"].append(r5)
        records["hybrid_rrf_rerank"]["mrr5"].append(m5)
        records["hybrid_rrf_rerank"]["ndcg5"].append(n5)
        records["hybrid_rrf_rerank"]["latency_ms"].append(lat_rerank)
        records["hybrid_rrf_rerank"]["nli_entail"].append(nli_res["entailment_prob"])

    rows = []
    for m in modes:
        rec, lo, hi = bootstrap_ci(records[m]["recall5"])
        mrr, _, _ = bootstrap_ci(records[m]["mrr5"])
        ndcg, _, _ = bootstrap_ci(records[m]["ndcg5"])
        p50_lat = round(float(np.percentile(records[m]["latency_ms"], 50)), 2)
        p95_lat = round(float(np.percentile(records[m]["latency_ms"], 95)), 2)
        rows.append({
            "Retrieval_Stage": m,
            "Recall@5 (%)": rec,
            "95% Bootstrap CI": f"[{lo}, {hi}]",
            "MRR@5 (%)": mrr,
            "nDCG@5 (%)": ndcg,
            "P50 Latency (ms)": p50_lat,
            "P95 Latency (ms)": p95_lat,
        })

    df_res = pd.DataFrame(rows)
    df_res.to_csv("results/rag_ablation_table.csv", index=False)

    mcnemar_tests = {
        "BM25_vs_DenseBGE": mcnemar_exact(np.array(records["bm25_sparse"]["recall5"]) > 0, np.array(records["dense_bge"]["recall5"]) > 0),
        "DenseBGE_vs_HybridRRF": mcnemar_exact(np.array(records["dense_bge"]["recall5"]) > 0, np.array(records["hybrid_rrf"]["recall5"]) > 0),
        "HybridRRF_vs_Reranked": mcnemar_exact(np.array(records["hybrid_rrf"]["recall5"]) > 0, np.array(records["hybrid_rrf_rerank"]["recall5"]) > 0),
    }

    with open("results/phase1_rag_ablation.json", "w") as f:
        json.dump({"ablation_rows": rows, "mcnemar_tests": mcnemar_tests, "records": records}, f, indent=2)

    print("\n=== Retrieval Ablation Study (SciFact, N=120 Scientific Queries) ===")
    print(df_res.to_markdown(index=False))

    print("\n=== Paired McNemar Exact Significance Tests (Recall@5) ===")
    print(pd.DataFrame([{"Comparison": k, **v} for k, v in mcnemar_tests.items()]).to_markdown(index=False))

if __name__ == "__main__":
    main()
