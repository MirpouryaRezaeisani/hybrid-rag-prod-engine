import json
import time
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sentence_transformers import SentenceTransformer

def bootstrap_ci(arr, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(arr, dtype=float)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(arr.mean()), 2), round(float(lo), 2), round(float(hi), 2)

class SemanticCacheBenchmark:
    """In-memory cosine-similarity semantic cache for repeated/paraphrased RAG queries."""
    def __init__(self, sim_threshold: float = 0.92):
        self.sim_threshold = sim_threshold
        self.keys: list[np.ndarray] = []
        self.values: list[dict] = []

    def lookup(self, q_emb: np.ndarray):
        if not self.keys:
            return None, 0.0
        mat = np.vstack(self.keys)
        sims = mat @ q_emb
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim >= self.sim_threshold:
            return self.values[best_idx], best_sim
        return None, best_sim

    def insert(self, q_emb: np.ndarray, payload: dict):
        self.keys.append(q_emb)
        self.values.append(payload)

def main():
    with open("configs/rag_prod.yaml") as f:
        cfg = yaml.safe_load(f)

    with open("results/phase1_rag_ablation.json") as f:
        p1 = json.load(f)

    records = p1["records"]
    mcnemar_tests = p1["mcnemar_tests"]

    modes = [
        ("bm25_sparse", "BM25 Sparse"),
        ("dense_bge", "Dense (BGE-Small)"),
        ("hybrid_rrf", "Hybrid (BM25 + BGE RRF)"),
        ("hybrid_rrf_rerank", "Hybrid RRF + Cross-Encoder"),
    ]

    ablation_rows = []
    for m_id, m_label in modes:
        rec, r_lo, r_hi = bootstrap_ci(records[m_id]["recall5"])
        mrr, m_lo, m_hi = bootstrap_ci(records[m_id]["mrr5"])
        ndcg, n_lo, n_hi = bootstrap_ci(records[m_id]["ndcg5"])
        p50 = round(float(np.percentile(records[m_id]["latency_ms"], 50)), 2)
        p95 = round(float(np.percentile(records[m_id]["latency_ms"], 95)), 2)
        ablation_rows.append({
            "Stage": m_label,
            "Recall@5 (%)": rec,
            "Recall 95% CI": f"[{r_lo}, {r_hi}]",
            "MRR@5 (%)": mrr,
            "nDCG@5 (%)": ndcg,
            "P50 (ms)": p50,
            "P95 (ms)": p95,
            "rec_lo": r_lo,
            "rec_hi": r_hi,
        })

    df_ab = pd.DataFrame(ablation_rows)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bi_enc = SentenceTransformer(cfg["models"]["bi_encoder"], device=device)

    from datasets import load_dataset
    queries_ds = load_dataset("mteb/scifact", "queries", split="queries")
    sample_queries = [r["text"] for r in queries_ds][:60]
    traffic = []
    for idx, q in enumerate(sample_queries):
        traffic.append(q)
        if idx % 2 == 0:
            traffic.append(q)
        else:
            traffic.append("Can you verify whether " + q[0].lower() + q[1:])

    cache = SemanticCacheBenchmark(sim_threshold=cfg["guardrails"]["semantic_cache_sim_threshold"])
    cold_lats, hit_lats = [], []
    hits = 0
    avg_full_rag_ms = float(np.mean(records["hybrid_rrf_rerank"]["latency_ms"]))

    for q in traffic:
        t0 = time.perf_counter()
        q_emb = bi_enc.encode([q], normalize_embeddings=True, show_progress_bar=False)[0]
        cached_val, sim = cache.lookup(q_emb)
        if cached_val is not None:
            hits += 1
            hit_lats.append((time.perf_counter() - t0) * 1000.0)
        else:
            cache.insert(q_emb, {"answer": "grounded_evidence", "sim": sim})
            cold_lats.append((time.perf_counter() - t0) * 1000.0 + avg_full_rag_ms)

    nli_scores = np.array(records["hybrid_rrf_rerank"]["nli_entail"], dtype=float)
    thresh = cfg["guardrails"]["entailment_threshold"]
    grounded_pct = round(float((nli_scores >= thresh).mean() * 100.0), 2)

    prod_bench = {
        "total_simulated_queries": len(traffic),
        "semantic_cache_hit_rate_pct": round(hits / len(traffic) * 100.0, 2),
        "cold_path_p50_ms": round(float(np.percentile(cold_lats, 50)), 2),
        "cold_path_p95_ms": round(float(np.percentile(cold_lats, 95)), 2),
        "cache_hit_p50_ms": round(float(np.percentile(hit_lats, 50)), 2) if hit_lats else 0.0,
        "cache_hit_p95_ms": round(float(np.percentile(hit_lats, 95)), 2) if hit_lats else 0.0,
        "nli_mean_entailment": round(float(nli_scores.mean()), 4),
        "nli_grounded_pass_rate_pct": grounded_pct,
        "nli_abstained_low_evidence_pct": round(100.0 - grounded_pct, 2),
    }

    with open("results/phase2_production_report.json", "w") as f:
        json.dump({
            "ablation_table": ablation_rows,
            "mcnemar_tests": mcnemar_tests,
            "production_cache_and_nli": prod_bench,
        }, f, indent=2)

    print("\n=== Table 1: Multi-Stage RAG Retrieval Ablation (SciFact, N=120 Queries) ===")
    print(df_ab[["Stage", "Recall@5 (%)", "Recall 95% CI", "MRR@5 (%)", "nDCG@5 (%)", "P50 (ms)", "P95 (ms)"]].to_markdown(index=False))

    print("\n=== Table 2: Paired McNemar Exact Significance Tests (Recall@5) ===")
    print(pd.DataFrame([{"Comparison": k, **v} for k, v in mcnemar_tests.items()]).to_markdown(index=False))

    print("\n=== Table 3: Production Semantic Cache & DeBERTa-v3 NLI Guardrail Metrics ===")
    print(pd.DataFrame([prod_bench]).to_markdown(index=False))

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.5), dpi=160)

    x = np.arange(len(modes))
    w = 0.26
    axes[0].bar(x - w, df_ab["Recall@5 (%)"], w, label="Recall@5 (%)", color="#457b9d", edgecolor="black", linewidth=0.6)
    axes[0].bar(x, df_ab["MRR@5 (%)"], w, label="MRR@5 (%)", color="#2a9d8f", edgecolor="black", linewidth=0.6)
    axes[0].bar(x + w, df_ab["nDCG@5 (%)"], w, label="nDCG@5 (%)", color="#e76f51", edgecolor="black", linewidth=0.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["BM25\nSparse", "Dense\n(BGE)", "Hybrid\n(RRF)", "Hybrid +\nReranker"], fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Retrieval Score (%)", fontsize=10.5, fontweight="bold")
    axes[0].set_title("A. Multi-Stage Retrieval Ablation (SciFact)", fontsize=11.5, fontweight="bold")
    axes[0].legend(fontsize=8.5, loc="lower right")

    lat_labels = ["BM25\nOnly", "Dense\n(BGE)", "Hybrid\nRRF", "RRF +\nReranker", "Semantic\nCache Hit"]
    p50_vals = df_ab["P50 (ms)"].tolist() + [prod_bench["cache_hit_p50_ms"]]
    p95_vals = df_ab["P95 (ms)"].tolist() + [prod_bench["cache_hit_p95_ms"]]
    xl = np.arange(len(lat_labels))
    b1 = axes[1].bar(xl - 0.18, p50_vals, 0.35, label="P50 Latency (ms)", color="#2a9d8f", edgecolor="black", linewidth=0.6)
    b2 = axes[1].bar(xl + 0.18, p95_vals, 0.35, label="P95 Tail Latency (ms)", color="#f4a261", edgecolor="black", linewidth=0.6)
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels(lat_labels, fontsize=9, fontweight="bold")
    axes[1].set_ylim(0, max(p95_vals) * 1.25)
    axes[1].set_ylabel("Latency (ms)", fontsize=10.5, fontweight="bold")
    axes[1].set_title("B. Pipeline Latency & Semantic Cache Speedup", fontsize=11.5, fontweight="bold")
    axes[1].legend(fontsize=9, loc="upper left")
    for bar in b2:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    axes[2].hist(nli_scores, bins=18, color="#457b9d", edgecolor="black", alpha=0.85)
    axes[2].axvline(thresh, color="#d62828", linestyle="--", linewidth=2.2, label=f"Grounding Threshold ({thresh})")
    axes[2].set_xlabel("DeBERTa-v3 NLI Entailment Probability", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Query Count (N = 120)", fontsize=10.5, fontweight="bold")
    axes[2].set_title(f"C. NLI Faithfulness Guardrail ({grounded_pct}% Grounded)", fontsize=11.5, fontweight="bold")
    axes[2].legend(fontsize=9, loc="upper center")

    plt.tight_layout()
    out_fig = "assets/hybrid_rag_prod_benchmark.png"
    plt.savefig(out_fig, bbox_inches="tight")
    plt.show()
    print(f"\nSaved publication figure to {out_fig}")

if __name__ == "__main__":
    main()
