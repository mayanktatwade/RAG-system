# Production-Grade RAG System — Project Plan

## Goal
Build an "ask my doc" system for a specific domain (pick one: legal contracts, internal engineering docs, medical guidelines, financial filings) that answers questions **only from retrieved evidence**, cites sources, and refuses when it doesn't know.

Pick a domain now — it shapes chunking strategy, eval questions, and UI. Recommendation: start with something you have real documents for (10–50 PDFs/markdown files).

---

## Phase 1 — Basic RAG Pipeline

**Outcome:** Ask a question, get an answer with citations, from a small doc set.

### Steps
1. **Document ingestion**
   - Load PDFs/docx/md/html → plain text. Tools: `pypdf`/`pdfplumber`, `unstructured`, `python-docx`.
   - Preserve metadata: source filename, page number, section heading.
2. **Chunking**
   - Start with fixed-size chunking (500–800 tokens, 10–15% overlap).
   - Then try structure-aware chunking (split on headings/paragraphs) — compare quality later.
   - Tools: `langchain.text_splitter`, `llama_index` node parsers, or write your own.
3. **Embeddings**
   - Use a solid open embedding model: `bge-small/base`, `e5-large-v2`, or OpenAI `text-embedding-3-small`.
   - Store embedding model version alongside vectors (you'll need to re-embed if you change it).
4. **Vector store**
   - Chroma (simplest local start) or Qdrant/Weaviate/pgvector if you want something closer to production.
   - Store chunk text + metadata + embedding.
5. **Retrieval**
   - Top-k similarity search (k=4–6 to start).
6. **Answer generation**
   - Prompt template: inject retrieved chunks, force the model to cite chunk IDs/sources inline.
   - Use Claude or GPT via API. Keep prompt strict: "Answer only using the provided context. Cite the source for every claim."
7. **Citations**
   - Map cited chunk IDs back to filename + page/section, show in output.

### Deliverable
CLI or simple Streamlit app: type a question → get answer + citation list.

### Skills to learn here
- Text splitting tradeoffs (chunk size vs. context loss)
- Embedding basics (cosine similarity, dimensionality)
- Prompt engineering for grounded answers

---

## Phase 2 — Production Quality Retrieval

**Outcome:** Retrieval is accurate enough to trust; system says "I don't know" instead of hallucinating.

### Steps
1. **Hybrid retrieval**
   - Add BM25 (keyword/sparse) alongside vector (dense) search. Tools: `rank_bm25`, or Elasticsearch/OpenSearch BM25, or Qdrant's built-in hybrid support.
   - Combine scores with Reciprocal Rank Fusion (RRF) or weighted sum — don't hand-tune blindly, measure it (see Phase 3 eval set).
2. **Re-ranking**
   - Retrieve top ~20–30 candidates (hybrid), then re-rank with a cross-encoder: `bge-reranker-base/large`, `cohere rerank`, or `ms-marco-MiniLM`.
   - Keep top 3–5 after re-ranking to feed the LLM — this cuts noise a lot.
3. **Refusal / grounding enforcement**
   - Add a relevance threshold: if top re-ranked score is below X, don't call the LLM — return "insufficient evidence found."
   - In the generation prompt, explicitly instruct: "If the context doesn't contain the answer, say so — do not guess."
   - Optional: add a second-pass "faithfulness check" — ask the LLM (or a smaller judge model) whether the answer is actually supported by the cited chunks; reject/flag if not.
4. **Query improvements (optional but valuable)**
   - Query rewriting/expansion for vague questions.
   - Metadata filtering (e.g., "only search 2023 docs") if your domain has filterable fields.
5. **Latency & cost tracking**
   - Log retrieval time, generation time, token usage per query — you'll need this for Phase 3 CI gating too.

### Deliverable
Same app, now with hybrid + rerank + refusal logic, and a simple `/debug` view showing raw retrieved chunks, scores, and why an answer was accepted/refused.

### Skills to learn here
- Sparse vs dense retrieval tradeoffs
- Cross-encoder vs bi-encoder (why rerankers are slower but more accurate)
- Score calibration / threshold tuning
- Groundedness / faithfulness evaluation concepts

---

## Phase 3 — Evaluation & CI

**Outcome:** You can prove the system works and catch regressions automatically.

### Steps
1. **Build a golden eval set**
   - 50–150 question/answer pairs from your actual documents, each with:
     - question
     - expected answer (or key facts that must appear)
     - expected source chunk(s)/citation
   - Include edge cases: unanswerable questions (should trigger refusal), ambiguous questions, multi-hop questions needing 2+ chunks.
   - Write these by hand or semi-automate generation with an LLM, then manually verify — don't trust auto-generated eval data blindly.
2. **Define metrics**
   - **Retrieval metrics:** Recall@k, MRR (mean reciprocal rank) — did the right chunk get retrieved?
   - **Generation metrics:** answer correctness (exact match / LLM-judge scoring), citation accuracy (cited source actually supports the claim), faithfulness (no hallucinated facts), refusal accuracy (correctly says "I don't know" on unanswerable questions).
   - Tools: `ragas` (purpose-built RAG eval library), `deepeval`, or roll your own scoring with an LLM-as-judge prompt.
3. **Automate the eval run**
   - Script that runs the full golden set through the pipeline and outputs a report (JSON/CSV) with per-metric scores.
4. **Wire into CI**
   - GitHub Actions workflow: on every PR, run the eval script.
   - Set a threshold (e.g., retrieval Recall@5 ≥ 0.85, faithfulness ≥ 0.9) — fail the build if scores drop below it.
   - Cache/version your vector index so CI runs are fast and reproducible.
5. **Track over time**
   - Log eval scores per commit (simple CSV + chart, or a tool like Weights & Biases) so you can see drift as you tune chunking/reranking/prompts.

### Deliverable
`eval/golden_set.json`, `eval/run_eval.py`, `.github/workflows/rag-eval.yml` that fails the build on regression, plus a results dashboard (even a simple markdown/HTML report is fine).

### Skills to learn here
- RAG-specific evaluation methodology (this is the most "production" and most overlooked skill)
- LLM-as-judge prompting and its pitfalls
- CI/CD basics (GitHub Actions)
- Regression testing mindset applied to ML systems

---

## Suggested Tech Stack Summary

| Layer | Options |
|---|---|
| Doc parsing | `unstructured`, `pypdf`, `pdfplumber` |
| Chunking | `langchain`, `llama_index` |
| Embeddings | `bge`, `e5`, OpenAI `text-embedding-3-small` |
| Vector DB | Chroma → Qdrant/pgvector for scale |
| Keyword search | `rank_bm25`, OpenSearch |
| Re-ranker | `bge-reranker`, Cohere Rerank |
| LLM | Claude API / OpenAI API |
| Eval | `ragas`, `deepeval` |
| CI | GitHub Actions |
| App layer | Streamlit / FastAPI + simple frontend |

## Suggested Build Order (time-boxed)
1. Week 1: Phase 1 end-to-end on 10 docs
2. Week 2: Add hybrid search + reranker (Phase 2)
3. Week 3: Add refusal logic + debug view
4. Week 4: Build golden eval set + metrics script
5. Week 5: Wire CI, tune thresholds, write up results

## Stretch Goals (after core is solid)
- Multi-hop reasoning (chain retrieval across multiple queries)
- Conversation memory (follow-up questions)
- Source document highlighting in UI (show exact passage, not just filename)
- Feedback loop: thumbs up/down on answers feeding back into eval set
