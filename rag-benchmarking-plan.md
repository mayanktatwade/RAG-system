# RAG Benchmarking Plan — Comparative Evaluation Against Baselines

## Goal
Produce a defensible, resume-worthy claim like:
> "Benchmarked custom hybrid RAG pipeline against naive dense-retrieval RAG and LangChain/LlamaIndex default pipelines on [dataset], following [paper]'s evaluation protocol — achieved X% higher Recall@5 and Y% higher answer faithfulness."

That requires: a known benchmark dataset, a reproducible metric protocol (ideally from a paper), multiple systems run under identical conditions, and a results table you can defend if asked in an interview.

---

## Step 1 — Anchor to a Paper (pick one)

Anchoring to a specific paper gives you a citable protocol and legitimizes your metric choices.

**Recommended: RAGAS (Es et al., 2023) — "RAGAS: Automated Evaluation of Retrieval Augmented Generation"**
- Most widely adopted, has an actual pip-installable library (`ragas`), so implementation effort is low.
- Defines: **Faithfulness**, **Answer Relevancy**, **Context Precision**, **Context Recall** — reference-free and reference-based metrics.
- arXiv: `2309.15217`

**Alternative options:**
- **Lewis et al., 2020** — "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (the original RAG paper) — good if you want to frame this as "reproducing/extending the original RAG evaluation setup" (they use Exact Match / F1 on Natural Questions, TriviaQA).
- **RGB Benchmark (Chen et al., 2024)** — "Benchmarking Large Language Models in Retrieval-Augmented Generation" — tests noise robustness, negative rejection (refusal), counterfactual robustness — directly maps to your refusal-gate feature, strong fit if you want to specifically showcase that.
- **CRAG Benchmark (Meta, 2024)** — "Comprehensive RAG Benchmark" — large, realistic, has a public leaderboard for comparison context.

**Recommendation for you specifically:** Use **RAGAS** as the primary metric framework (fast to implement, standard, has a library) AND cite **RGB Benchmark**'s refusal/noise-robustness framing when describing your refusal gate — this lets you claim two things: standard metric compliance + a specific robustness dimension most naive RAG systems don't test.

---

## Step 2 — Choose the Dataset

Pick a dataset that is:
1. Public (reproducible, verifiable)
2. Has a query set (or you can generate one)
3. Matches your existing domain choice from earlier

**Options:**
- **General QA:** Natural Questions (subset), HotpotQA (multi-hop) — good for a domain-agnostic benchmark story
- **Domain-specific:** CUAD (legal contracts) — pairs well with your earlier plan, and lets you say "domain-specific benchmark" rather than generic QA
- **RAG-specific:** A subset of **RAGBench** (Hugging Face: `rungalileo/ragbench`) — already formatted for RAG eval, saves you dataset-prep time

**Recommendation:** Use a ~100–200 question subset of **RAGBench** or **CUAD** (whichever matches your earlier domain choice). Keep the query count small enough to run all systems within API budget, large enough for statistically meaningful comparison (100+ is fine for a resume-level benchmark, not a paper).

---

## Step 3 — Define Baseline Systems to Compare Against

You need at least 2 baselines besides your system, run on **identical data, identical queries, identical LLM** (control for LLM choice — only the retrieval/pipeline should differ).

| System | What it represents | How to build it fast |
|---|---|---|
| **Baseline A: Naive RAG** | Simplest possible RAG (dense-only, no rerank, no refusal) | Your own Phase 1 code, or a 20-line LangChain script |
| **Baseline B: LangChain default `RetrievalQA`** | Widely-used off-the-shelf framework pipeline | `langchain.chains.RetrievalQA` with default Chroma retriever |
| **Baseline C (optional): LlamaIndex default `VectorStoreIndex.as_query_engine()`** | Another dominant framework, adds credibility | `llama_index` default query engine |
| **Your system** | Full hybrid + rerank + refusal pipeline | Existing code |

This directly supports the "vs. LangChain/LlamaIndex" differentiator you already wrote in your project summary — now you'll have numbers to back that claim instead of just an architectural assertion.

---

## Step 4 — Metrics to Compute (per system, same test set)

### Retrieval quality
- **Recall@k** — did the retrieved chunks contain the ground-truth passage?
- **Context Precision** (RAGAS) — are retrieved chunks actually relevant, not just topically near?
- **MRR** — how high does the first relevant chunk rank?

### Generation quality
- **Faithfulness** (RAGAS) — is every claim in the answer supported by retrieved context? (catches hallucination)
- **Answer Relevancy** (RAGAS) — does the answer actually address the question?
- **Answer Correctness** — compare against ground-truth answer (exact match / F1 / LLM-judge)

### Your system's unique angle (use RGB Benchmark framing)
- **Refusal accuracy** — correct "I don't know" on unanswerable/noisy queries (most baselines have NO refusal mechanism at all — this is your strongest differentiator, make it a headline metric)
- **Noise robustness** — inject irrelevant documents into the corpus, measure if the system still avoids using them (naive RAG systems typically degrade badly here)

### Efficiency (secondary but resume-relevant)
- **Latency** (p50/p95 per query)
- **Cost per query** (token usage × pricing)

---

## Step 5 — Experiment Design

1. **Fix the corpus** — ingest the exact same document set into all systems (same chunk size where possible, note if a baseline's defaults differ — this is a valid experimental note, not a flaw).
2. **Fix the LLM** — use the same generation model (e.g., same Claude or GPT model) across all systems so you're isolating the retrieval/pipeline effect, not the LLM effect.
3. **Fix the query set** — same 100–200 questions run through all 3–4 systems.
4. **Run each system, log:** retrieved chunks, generated answer, latency, token usage.
5. **Score with RAGAS** (and your existing `eval/metrics.py`) uniformly across all systems' outputs.
6. **Add the noise-robustness test:** for a subset of queries, inject 3-5 irrelevant/distractor chunks into the corpus and re-run — measure accuracy degradation per system.
7. **Add the refusal test:** include ~20 genuinely unanswerable questions (out-of-corpus) — measure refusal accuracy per system (baselines will likely score ~0 here since they have no refusal mechanism — expect this and frame it correctly).

---

## Step 6 — Implementation Plan (IDE-executable)

```
benchmark/
├── datasets/
│   └── prepare_dataset.py       # Download/subset RAGBench or CUAD, build query set
├── systems/
│   ├── run_naive_rag.py         # Baseline A
│   ├── run_langchain_rag.py     # Baseline B
│   ├── run_llamaindex_rag.py    # Baseline C (optional)
│   └── run_my_system.py         # Wraps your existing pipeline
├── noise_injection.py           # Adds distractor docs for robustness test
├── run_benchmark.py             # Orchestrates: for each system -> run all queries -> save results
├── score_ragas.py               # Runs RAGAS metrics on saved outputs
├── score_custom.py              # Runs your existing recall/MRR/refusal metrics
├── results/
│   ├── raw_outputs/              # Per-system, per-query raw results (JSON)
│   ├── scores.csv                # Aggregated metric table
│   └── benchmark_report.md       # Final writeup (auto-generated or manual)
└── requirements.txt              # ragas, langchain, llama-index, etc.
```

### Suggested build order
1. `prepare_dataset.py` — get your 100-200 question set with ground-truth answers/sources
2. `run_naive_rag.py` + `run_my_system.py` — get your two most important systems working first
3. `score_ragas.py` — validate the scoring pipeline on a small sample (5-10 questions) before scaling up
4. Add `run_langchain_rag.py` (and LlamaIndex if time allows)
5. Run full benchmark across all systems
6. Add noise injection + refusal test as a second experiment pass
7. Generate `benchmark_report.md` with the final comparison table

### Key libraries
```
pip install ragas langchain langchain-community llama-index chromadb datasets
```

---

## Step 7 — Results Table Format (what goes on your resume-supporting doc)

| System | Recall@5 | Context Precision | Faithfulness | Answer Relevancy | Refusal Accuracy | p50 Latency |
|---|---|---|---|---|---|---|
| Naive RAG (dense-only) | ... | ... | ... | ... | 0% (no mechanism) | ... |
| LangChain `RetrievalQA` | ... | ... | ... | ... | 0% (no mechanism) | ... |
| **Your Hybrid RAG** | ... | ... | ... | ... | ... | ... |

Also include a **noise-robustness sub-table** (accuracy with 0 vs. 3 vs. 5 distractor chunks injected) — this is usually where naive systems visibly fall apart and hybrid+rerank+refusal systems hold up, making a strong visual story.

---

## Step 8 — Turning This Into a Resume Line

Once you have real numbers, something like:

> "Designed and ran a comparative RAG benchmark (RAGAS protocol, RAGBench/CUAD dataset) evaluating a custom hybrid retrieval + reranking + refusal-gated pipeline against naive dense RAG and LangChain baselines — achieved X% higher Faithfulness and Y% higher noise-robustness accuracy under identical LLM and corpus conditions."

Keep the actual numbers ready to discuss in interviews — expect to be asked to walk through methodology, so know exactly what dataset, LLM, and metric definitions you used.

---

## Practices Used in RAG Benchmarking — Reference Summary

**Standard metric categories:**
- **Retrieval metrics:** Recall@k, Precision@k, MRR, nDCG, Context Precision/Recall (RAGAS)
- **Generation metrics:** Faithfulness/groundedness, Answer Relevancy, Answer Correctness (EM/F1 or LLM-judge)
- **Robustness metrics:** Noise robustness, negative rejection/refusal accuracy, counterfactual robustness (RGB Benchmark)
- **Efficiency metrics:** Latency (p50/p95), cost per query, throughput

**Standard practices:**
- Control for LLM choice across systems being compared (isolate the retrieval/pipeline variable)
- Use the same corpus and chunking where feasible; document any unavoidable differences
- Include unanswerable/adversarial queries, not just easy factual questions
- Use both rule-based metrics (Recall, EM) and LLM-as-judge metrics (Faithfulness, Relevancy) — they catch different failure modes
- Report latency/cost alongside accuracy — production RAG is always a trade-off, not accuracy-only
- Version and publish the eval set + results for reproducibility (put `benchmark/` folder in your public repo)

**Well-known reference benchmarks to know by name (useful for interview conversation):**
- RAGAS (2023) — metric framework
- RGB Benchmark (2024) — robustness-focused
- CRAG (Meta, 2024) — large-scale, has a leaderboard
- MTEB (embedding benchmark, not RAG-specific but relevant if asked about embedding model choice)
