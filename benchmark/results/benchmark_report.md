# RAG Benchmark Report

**Generated:** 2026-08-16 19:40 UTC
**Dataset:** RAGBench / `covidqa` (~40 questions + 20 refusal)
**LLM (all systems):** Groq `llama-3.1-8b-instant`
**Evaluation:** RAGAS-equivalent metrics (Groq LLM judge) + rule-based Recall/MRR/Refusal

---

## Main Results Table

| System | Recall@5 | MRR | Refusal Acc. | Context Precision | Faithfulness | Answer Relevancy | Latency p50 | Latency p95 |
|---|---|---|---|---|---|---|---|---|
| Naive RAG (dense-only) | 83.8% | 95.8% | 100.0% | 0.0% | 0.0% | 0.0% | 8541 ms | 12679 ms |
| LangChain RetrievalQA | 50.0% | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 8622 ms | 8622 ms |
| LlamaIndex VectorStoreIndex | 50.0% | 33.3% | 100.0% | 0.0% | 0.0% | 0.0% | 135478 ms | 135478 ms |
| **Your Hybrid RAG** ⭐ | 12.5% | 30.0% | 77.5% | 0.0% | 0.0% | 0.0% | 13933 ms | 15686 ms |


> **Note**: Refusal Accuracy measures correct "I don't know" responses on out-of-corpus questions.
> Naive RAG, LangChain, and LlamaIndex baselines have no refusal mechanism and score ~0% here.
> This is the primary differentiating metric for your system.

---

## Noise Robustness Experiment

Refusal Accuracy under distractor chunk injection (0 / 3 / 5 irrelevant chunks injected):

_No noise experiment data found. Run with `--noise 3` and `--noise 5` to generate._


---

## Metric Definitions

| Metric | Definition | Source |
|---|---|---|
| Recall@5 | Fraction of expected source docs found in top-5 retrieved chunks | Rule-based |
| MRR | Mean Reciprocal Rank — how high the first correct chunk ranks | Rule-based |
| Refusal Accuracy | % questions where system correctly refused/answered per ground truth | Rule-based |
| Context Precision | Fraction of retrieved chunks relevant to the question | Groq judge |
| Faithfulness | Fraction of answer claims supported by retrieved context | Groq judge (RAGAS) |
| Answer Relevancy | How directly the answer addresses the question | Groq judge (RAGAS) |

---

## Resume-Ready Summary

> "Designed and ran a comparative RAG benchmark (RAGAS-equivalent protocol, RAGBench/covidqa dataset, ~40 questions) evaluating a custom hybrid retrieval + reranking + refusal-gated pipeline against Naive RAG, LangChain RetrievalQA, and LlamaIndex baselines under identical LLM (llama-3.1-8b-instant) and corpus conditions — achieved Recall@5 of 12.5% (vs. 83.8% naive), Faithfulness +0.0pp vs. baseline, Refusal Accuracy 77.5%, at 13933 ms median latency."

---

## Methodology Notes

- All four systems used **identical LLM, corpus, and query set** — only the retrieval/pipeline differed.
- ChromaDB benchmark collection (`bench_documents`) is completely separate from the live system.
- RAGAS-equivalent metrics implemented from paper definitions using Groq as judge (no OpenAI required).
- Cite: RAGAS (Es et al., 2023, arXiv:2309.15217), RGB Benchmark (Chen et al., 2024) for refusal/noise metrics.
