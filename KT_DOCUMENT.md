# Knowledge Transfer Document
## Production-Grade RAG System with Hybrid Retrieval & Benchmarking

**Project Name:** Production RAG System  
**Author:** Mayank  
**Date:** August 2026  
**Version:** 1.0  
**Tech Stack:** Python, ChromaDB, Sentence Transformers, Groq/OpenAI/Anthropic LLMs, Streamlit

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Core Features](#3-core-features)
4. [Technical Implementation](#4-technical-implementation)
5. [Benchmarking Framework](#5-benchmarking-framework)
6. [Setup & Deployment](#6-setup--deployment)
7. [Configuration Guide](#7-configuration-guide)
8. [Usage Examples](#8-usage-examples)
9. [Troubleshooting](#9-troubleshooting)
10. [Future Enhancements](#10-future-enhancements)

---

## 1. Project Overview

### 1.1 Purpose
This project implements a **production-grade Retrieval-Augmented Generation (RAG) system** designed to answer questions from private document collections with strong grounding, source traceability, and quality assurance mechanisms.

### 1.2 Key Differentiators
- **Built from scratch** - No heavy frameworks (LangChain/LlamaIndex) for full transparency
- **Hybrid retrieval** - Combines semantic (dense) + keyword (BM25) search
- **Grounding contract** - LLM strictly answers only from retrieved context
- **Refusal mechanism** - Intelligently refuses when context is insufficient
- **Comprehensive benchmarking** - Evaluated against industry-standard baselines

### 1.3 Use Cases
- Internal knowledge base Q&A
- Technical documentation search
- Research paper analysis
- Compliance document querying
- Customer support automation

---

## 2. System Architecture

### 2.1 High-Level Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    User Interface                        │
│  • Streamlit App (Dark Mode)                            │
│  • CLI Tools (Typer + Rich)                             │
└──────────────────────────────────────────────────────────┘
                            ↓
┌──────────────────────────────────────────────────────────┐
│                  Orchestration Layer                     │
│  • RAGPipeline (src/pipeline.py)                        │
│  • Config Management (Pydantic + .env)                  │
└──────────────────────────────────────────────────────────┘
                            ↓
┌──────────────────────────────────────────────────────────┐
│                   Processing Layer                       │
│  ┌──────────┐  ┌───────────┐  ┌──────────────┐        │
│  │Ingestion │  │ Retrieval │  │  Generation  │        │V
│  │• Loader  │  │ • Hybrid  │  │  • Generator │        │
│  │• Chunker │  │ • Reranker│  │  • Judge     │        │
│  └──────────┘  └───────────┘  └──────────────┘        │
└──────────────────────────────────────────────────────────┘
                            ↓
┌──────────────────────────────────────────────────────────┐
│                Storage & ML Layer                        │
│  • ChromaDB (Vector Store)                              │
│  • BM25 Index (In-memory)                               │
│  • Sentence Transformers (bge-base-en-v1.5)            │
│  • LLM Providers (Groq/OpenAI/Anthropic)               │
└──────────────────────────────────────────────────────────┘
```

### 2.2 Data Flow

```
Documents → Loader → Chunker → Embedder → ChromaDB
                                             ↓
Query → Embedder → [Dense + BM25] → RRF → Reranker → Refusal Gate → LLM → Answer + Citations
```

---

## 3. Core Features

### Feature 1: Multi-Format Document Ingestion

**Purpose:** Load and process documents from various formats into the vector database

**Supported Formats:**
- PDF (PyMuPDF for fast extraction)
- Markdown (.md)
- HTML
- DOCX (Microsoft Word)
- TXT (plain text)

**Implementation:**
- **Module:** `src/ingestion/loader.py`
- **Key Function:** `DocumentLoader.load_dir(path)`
- **Metadata Extracted:** Filename, page numbers, document structure

**Technical Details:**
```python
# Loader selects appropriate parser based on file extension
# Recursive directory scanning with pattern matching
# Metadata preservation for citation traceability
```

**Configuration:**
```bash
# No specific config needed - auto-detects file types
```

---

### Feature 2: Intelligent Chunking Strategy

**Purpose:** Split documents into optimal-sized chunks for embedding and retrieval

**Approach:**
- **Token-aware splitting** - Targets ~600 tokens per chunk (~2400 characters)
- **Overlap management** - 80-token overlap preserves context across boundaries
- **Structure preservation** - Respects document sections and headings

**Implementation:**
- **Module:** `src/ingestion/chunker.py`
- **Algorithm:** `RecursiveCharacterTextSplitter` from `langchain-text-splitters`
- **Key Parameters:** `chunk_size=600`, `chunk_overlap=80`

**Technical Details:**
```python
# Hierarchical splitting (paragraphs → sentences → words)
# Token estimation: ~4 characters = 1 token
# Maintains readability and semantic coherence
```

**Configuration:**
```bash
CHUNK_SIZE=600           # Target tokens per chunk
CHUNK_OVERLAP=80         # Token overlap between chunks
```

**Why These Values:**
- 600 tokens fits well within typical embedding model contexts (512-768)
- 80-token overlap ensures no information loss at boundaries
- Balances granularity vs. context preservation

---

### Feature 3: Dense (Semantic) Vector Search

**Purpose:** Find semantically similar chunks using neural embeddings

**Model:** `BAAI/bge-base-en-v1.5`
- 768-dimensional embeddings
- State-of-the-art multilingual model
- Optimized for retrieval tasks

**Implementation:**
- **Module:** `src/embeddings/embedder.py`
- **Vector Store:** `src/vectorstore/store.py` (ChromaDB wrapper)
- **Device:** CUDA (GPU) or CPU with automatic fallback

**Technical Details:**
```python
# Batch processing for efficient vectorization
# Persistent storage (SQLite + flat files)
# Cosine similarity for ranking
```

**Configuration:**
```bash
EMBED_MODEL=BAAI/bge-base-en-v1.5
EMBED_DEVICE=cuda         # Use GPU if available
CHROMA_PATH=./data/chroma
CHROMA_COLLECTION=rag_documents
```

**Query Process:**
1. Embed query using same model
2. ChromaDB performs cosine similarity search
3. Returns top-k candidates with scores

---

### Feature 4: BM25 Keyword Search

**Purpose:** Capture exact keyword matches that semantic search might miss

**Algorithm:** BM25 Okapi
- TF-IDF based with document length normalization
- Industry standard for keyword retrieval
- Complementary to dense search

**Implementation:**
- **Module:** `src/retrieval/bm25_index.py`
- **Library:** `rank-bm25`
- **Storage:** In-memory (rebuilt on-demand)

**Technical Details:**
```python
# Tokenization on whitespace + lowercase
# No stemming/lemmatization (preserves exact terms)
# Fast: ~1-2ms for 1000s of documents
```

**Configuration:**
```bash
RETRIEVAL_MODE=hybrid     # Enable BM25 + dense
HYBRID_TOP_K=20          # Candidates per retriever
```

**When BM25 Wins:**
- Queries with specific product names/codes
- Acronyms and abbreviations
- Exact phrase matching
- Domain-specific terminology

---

### Feature 5: Hybrid Retrieval with RRF

**Purpose:** Combine semantic and keyword search for best-of-both-worlds

**Approach:** Reciprocal Rank Fusion (RRF)
```
RRF_score(doc) = Σ [1 / (k + rank_i(doc))]
where k = 60 (empirically optimal)
```

**Implementation:**
- **Module:** `src/retrieval/retriever.py`
- **Process:**
  1. Dense retrieval → top-20 candidates
  2. BM25 retrieval → top-20 candidates
  3. RRF merges both ranked lists
  4. Returns unified top-k results

**Technical Details:**
```python
# RRF handles different score scales gracefully
# Position-based (rank) rather than score-based
# Proven effective in information retrieval research
```

**Configuration:**
```bash
RETRIEVAL_MODE=hybrid     # or "dense" for semantic-only
HYBRID_TOP_K=20          # Candidate pool per retriever
TOP_K=5                  # Final chunks to LLM
```

**Performance:**
- Retrieval time: ~50-100ms (GPU) or ~200-300ms (CPU)
- Recall improvement: ~5-15% over dense-only

---

### Feature 6: Cross-Encoder Reranking

**Purpose:** Precisely re-score retrieved chunks using query-document pairs

**Model:** `BAAI/bge-reranker-base`
- Cross-encoder architecture (more accurate than bi-encoder)
- Scores query-document relevance directly
- Fine-tuned for reranking tasks

**Implementation:**
- **Module:** `src/retrieval/reranker.py`
- **Device:** CPU (avoids VRAM contention with embedder)
- **Input:** Top-20 hybrid candidates
- **Output:** Top-5 reranked chunks

**Technical Details:**
```python
# Processes query-chunk pairs individually
# Returns normalized scores [0, 1]
# Adds ~200-300ms latency but significant accuracy boost
```

**Configuration:**
```bash
RERANK_MODEL=BAAI/bge-reranker-base
RERANK_DEVICE=cpu         # CPU to avoid GPU memory issues
RERANK_TOP_N=5           # Final chunks after reranking
RERANK_THRESHOLD=0.0     # Min score to keep (0 = disabled)
```

**When to Use:**
- Complex queries requiring nuanced understanding
- When precision is more important than speed
- To filter out topically similar but irrelevant chunks

---

### Feature 7: Intelligent Refusal Gate

**Purpose:** Refuse to answer when retrieved context quality is too low

**Mechanism:**
```python
if top_reranked_score < refusal_threshold:
    return "I don't have enough information to answer this question."
```

**Implementation:**
- **Module:** `src/retrieval/retriever.py` (check after reranking)
- **Threshold:** Configurable (0.0 = disabled, 0.3-0.5 = typical)

**Benefits:**
1. **Cost savings** - Avoids expensive LLM calls on bad context
2. **Accuracy** - Prevents hallucination on out-of-scope queries
3. **Speed** - Returns refusal in ~500ms vs 2-3s for full pipeline
4. **Trust** - Users know when system lacks knowledge

**Technical Details:**
```python
# Checks top rerank score only (not average)
# Separate threshold from rerank_threshold
# Logs refusal events for monitoring
```

**Configuration:**
```bash
REFUSAL_THRESHOLD=0.3    # 0.0 = disabled
                         # 0.3 = conservative
                         # 0.5 = aggressive
```

**Tuning Guide:**
- Lower threshold → answers more, risks hallucination
- Higher threshold → refuses more, safer but less helpful
- Monitor refusal rate in production (target: 5-15%)

---

### Feature 8: Grounded Answer Generation

**Purpose:** Generate answers strictly from retrieved context with inline citations

**LLM Providers Supported:**
- **Groq** - Fast inference (500+ tok/s), cheap, Llama models
- **OpenAI** - GPT-4o, GPT-4o-mini
- **Anthropic** - Claude Sonnet/Opus

**System Prompt:**
```python
"""You are a precise question-answering assistant. Rules:
1. Answer ONLY from provided context chunks
2. Cite EVERY claim using [CHUNK_ID] markers
3. Say "I don't have enough information" if context insufficient
4. NEVER use external knowledge or guess"""
```

**Implementation:**
- **Module:** `src/generation/generator.py`
- **Citation Mapping:** Automatic resolution of chunk IDs to sources
- **Retry Logic:** Exponential backoff for rate limits

**Technical Details:**
```python
# Constructs prompt with numbered chunks
# Parses [CHUNK_ID] citations from response
# Maps to human-readable sources (filename · page N)
```

**Configuration:**
```bash
LLM_PROVIDER=groq
GROQ_MODEL=llama-3.3-70b-versatile
ANTHROPIC_MODEL=claude-sonnet-4-5
OPENAI_MODEL=gpt-4o-mini
LLM_TEMPERATURE=0.1      # Low = deterministic
```

**Example Output:**
```
Question: "What is the LBW rule?"

Answer: "LBW (Leg Before Wicket) is a method of dismissal in cricket 
where the umpire judges that the ball would have hit the stumps [CHUNK_1]. 
The batsman is out if their leg prevents the ball from hitting the wicket 
when it pitches in line [CHUNK_3]."

Citations:
[CHUNK_1] cricket_rules.pdf · page 12 · LBW Rule Section
[CHUNK_3] cricket_rules.pdf · page 13 · LBW Conditions
```

---

### Feature 9: Optional Query Rewriting

**Purpose:** Expand or clarify user queries before retrieval

**Approach:** LLM-powered query enhancement
```python
# Example transformation:
Original: "What's the LBW rule?"
Rewritten: "What is the Leg Before Wicket dismissal rule in cricket? 
            How is it determined by umpires?"
```

**Implementation:**
- **Module:** `src/retrieval/query_rewriter.py`
- **Cost:** +1 LLM call per query (~200ms, ~$0.001)

**Trade-offs:**
- ✅ Pro: Better retrieval on vague queries
- ❌ Con: Adds latency and cost
- ❌ Con: May over-expand simple queries

**Configuration:**
```bash
ENABLE_QUERY_REWRITE=false   # Disabled by default
```

**When to Enable:**
- User queries are consistently vague
- Domain requires technical term expansion
- Retrieval recall is < 70%

---

### Feature 10: Optional Faithfulness Checking

**Purpose:** Post-generation LLM judge to verify answer grounding

**Approach:** Second LLM call analyzes answer vs. chunks
```python
Prompt: "Does this answer contain any claims not supported by the context?"
Output: faithfulness_score [0.0-1.0]
```

**Implementation:**
- **Module:** `src/generation/faithfulness.py`
- **Cost:** +1 LLM call per query (~300ms, ~$0.001)

**Trade-offs:**
- ✅ Pro: Catches hallucinations
- ✅ Pro: Provides quality metric
- ❌ Con: Doubles LLM cost
- ❌ Con: Adds latency

**Configuration:**
```bash
FAITHFULNESS_CHECK=false     # Disabled by default
```

**When to Enable:**
- High-stakes use case (medical, legal, compliance)
- During evaluation phase to measure quality
- When LLM has history of hallucination

---

### Feature 11: Streamlit Dark Mode UI

**Purpose:** Interactive web interface for querying and parameter tuning

**Features:**
- ✅ Real-time query submission
- ✅ Parameter sliders (top-k, retrieval mode, thresholds)
- ✅ Debug panel with chunk provenance
- ✅ Query history sidebar
- ✅ Citation display with scores
- ✅ Timing breakdown (retrieve, generate, judge)

**Implementation:**
- **Module:** `app/streamlit_app.py`
- **Styling:** Custom CSS (dark glassmorphism theme)
- **Fonts:** Google Inter font family

**Technical Details:**
```python
# Session state for query history
# Dynamic parameter overrides (doesn't modify .env)
# Progress indicators for long queries
# Expandable sections for raw chunk text
```

**Launch Command:**
```bash
streamlit run app/streamlit_app.py
```

**UI Components:**
1. **Main Panel** - Query input + answer display
2. **Sidebar** - Parameter controls
3. **Debug Panel** - Retrieved chunks with scores
4. **History** - Recent queries (expandable)
5. **Metrics Bar** - Timing + token usage

**Configuration:**
```bash
# No specific config - uses runtime parameter overrides
```

---

### Feature 12: CLI Tools

**Purpose:** Command-line interfaces for ingestion and querying

**Tool 1: Document Ingestion**
```bash
python scripts/ingest.py docs/raw/ [--clear] [--no-recursive]
```

**Features:**
- Recursive directory scanning
- Progress bars (Rich library)
- Optional collection clearing
- Metadata preservation

**Tool 2: Query Interface**
```bash
python scripts/query.py "Your question here" [--top-k 5] [--debug]
```

**Features:**
- Direct question answering
- Debug mode (shows retrieved chunks)
- Configurable top-k override
- Formatted output with citations

**Implementation:**
- **Modules:** `scripts/ingest.py`, `scripts/query.py`
- **CLI Framework:** Typer (type-safe, auto-help)
- **Output Formatting:** Rich (colors, tables, progress)

---

### Feature 13: Benchmarking Framework

**Purpose:** Evaluate system performance against industry-standard baselines

**Evaluation Dataset:**
- **Source:** RAGBench (Hugging Face: `rungalileo/ragbench`)
- **Subset:** `covidqa` (COVID-19 research papers)
- **Questions:** 150 total (configurable subset)
- **Ground Truth:** Expected sources per question

**Baseline Systems:**
1. **Naive RAG** - Dense-only retrieval, no reranking
2. **LangChain RetrievalQA** - Default framework pipeline
3. **LlamaIndex VectorStoreIndex** - Alternative framework
4. **Your System** - Full hybrid + reranking + refusal

**Metrics Computed:**

**Retrieval Metrics:**
- **Recall@5** - Fraction of expected sources found in top-5 chunks
- **MRR** (Mean Reciprocal Rank) - Ranking quality of first correct chunk
- **Citation Accuracy** - Cited sources match expected sources

**Generation Metrics (Optional LLM Judge):**
- **Faithfulness** - Answer claims supported by context (RAGAS)
- **Answer Relevancy** - Answer addresses the question (RAGAS)
- **Context Precision** - Retrieved chunks are relevant (RAGAS)

**Refusal Metrics:**
- **Refusal Accuracy** - Correct refuse/answer behavior on unanswerable questions

**Performance Metrics:**
- **Latency** (p50/p95) - Response time distribution
- **Token Usage** - LLM API consumption

**Implementation:**
- **Main Script:** `benchmark/run_benchmark.py`
- **Metrics:** `benchmark/score_custom.py` (rule-based)
- **LLM Judge:** `benchmark/score_ragas_equiv.py` (RAGAS-equivalent)
- **Report Generator:** `benchmark/generate_report.py`

**Usage:**
```bash
# Full benchmark (all systems, all metrics)
python benchmark/run_benchmark.py --systems naive,langchain,llamaindex,mine --questions 50

# Fast benchmark (no LLM judge)
python benchmark/run_benchmark.py --systems naive,mine --questions 40 --no-llm-judge

# Noise robustness test
python benchmark/run_benchmark.py --systems mine --questions 40 --noise 3
```

**Outputs:**
- `benchmark/results/scores.csv` - Aggregated metrics
- `benchmark/results/benchmark_report.md` - Formatted report
- `benchmark/results/raw_outputs/*.json` - Per-system detailed results

**Key Insight:**
- Benchmark corpus is **completely separate** from live system
- Uses `benchmark/data/chroma_bench` collection
- Ensures reproducible, isolated testing

---

### Feature 14: GPU Acceleration

**Purpose:** Speed up embedding generation using CUDA

**Hardware Support:**
- NVIDIA GPUs with CUDA capability
- Automatic fallback to CPU if GPU unavailable

**Implementation:**
- **Device Selection:** Automatic detection via PyTorch
- **Model Placement:**
  - Embedder: CUDA (GPU) - large batches during ingestion
  - Reranker: CPU - avoids VRAM contention

**Performance Impact:**
```
Embedding Time per Query:
- CPU: ~150-200ms
- GPU (RTX 3050): ~20-30ms
→ 5-7x speedup

Full Pipeline Latency:
- CPU: ~3-4 seconds
- GPU: ~1.5-2 seconds
```

**Configuration:**
```bash
EMBED_DEVICE=cuda        # or "cpu"
RERANK_DEVICE=cpu        # Keep on CPU to avoid OOM
```

**Why Separate Devices:**
- Consumer GPUs (12GB VRAM) can't fit both models
- Embedder benefits more from GPU (batch processing)
- Reranker is lightweight (small batches, ~20 pairs)

**Installation:**
```bash
# Install CUDA-enabled PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

---

### Feature 15: Configuration Management

**Purpose:** Centralized, type-safe configuration using Pydantic

**Implementation:**
- **Module:** `src/config.py`
- **Pattern:** Settings singleton from `.env` file
- **Validation:** Pydantic enforces types and constraints at startup

**Configuration File:** `.env`
```bash
# LLM Provider
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...

# Model Selection
GROQ_MODEL=llama-3.3-70b-versatile
EMBED_MODEL=BAAI/bge-base-en-v1.5

# Retrieval
RETRIEVAL_MODE=hybrid
TOP_K=5
HYBRID_TOP_K=20

# Reranking
RERANK_MODEL=BAAI/bge-reranker-base
RERANK_TOP_N=5
RERANK_THRESHOLD=0.0

# Quality Gates
REFUSAL_THRESHOLD=0.3

# Chunking
CHUNK_SIZE=600
CHUNK_OVERLAP=80
```

**Key Features:**
- ✅ Single source of truth
- ✅ No magic strings
- ✅ Runtime validation
- ✅ Environment variable binding
- ✅ Type hints throughout

**Usage in Code:**
```python
from src.config import settings

model_name = settings.groq_model
top_k = settings.top_k
```

---

### Feature 16: Logging & Observability

**Purpose:** Structured logging for debugging and monitoring

**Implementation:**
- **Framework:** Python `logging` module
- **Format:** Timestamp + level + module + message
- **Levels:** DEBUG, INFO, WARNING, ERROR

**Logged Events:**
- Document ingestion (files processed, chunks created)
- Query execution (retrieval time, chunks found, LLM latency)
- Refusal events (threshold, score)
- API errors (rate limits, timeouts)
- Configuration validation

**Log Output Example:**
```
2026-08-16 10:23:45 INFO [pipeline] Starting query: "What is LBW rule?"
2026-08-16 10:23:45 DEBUG [retriever] Dense search: 20 candidates (95ms)
2026-08-16 10:23:45 DEBUG [retriever] BM25 search: 20 candidates (12ms)
2026-08-16 10:23:45 DEBUG [reranker] Reranked to 5 chunks (215ms)
2026-08-16 10:23:46 INFO [generator] Generated answer (1245ms, 387 tokens)
2026-08-16 10:23:46 INFO [pipeline] Total latency: 1567ms
```

**Configuration:**
```bash
LOG_LEVEL=INFO    # DEBUG, INFO, WARNING, ERROR
```

---

### Feature 17: Error Handling & Retry Logic

**Purpose:** Graceful handling of transient failures

**LLM API Retries:**
- **Library:** `tenacity`
- **Strategy:** Exponential backoff (2s → 4s → 8s → 16s → 30s)
- **Max Attempts:** 3 retries
- **Retry Conditions:** Rate limits (429), timeouts, network errors

**Implementation:**
```python
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type((RateLimitError, Timeout))
)
def call_llm(prompt):
    # LLM call logic
```

**Graceful Degradation:**
- Retrieval failure → Return refusal instead of crashing
- ChromaDB unavailable → Clear error message
- BM25 index missing → Fall back to dense-only

**Validation:**
- Pydantic validates config at startup (fail-fast)
- Type hints catch errors during development

---

### Feature 18: Citation Provenance System

**Purpose:** Full traceability from answer to source documents

**Citation Format:**
```
[chunk_abc123] filename.pdf · page 5 · Section Title (score=0.87)
```

**Implementation:**
- **Chunk ID Generation:** UUID for each ingested chunk
- **Metadata Storage:** ChromaDB metadata fields
- **Citation Parsing:** Regex extraction from LLM response
- **Mapping:** Chunk ID → Metadata → Human-readable source

**Metadata Tracked:**
- Source filename
- Page number (for PDFs)
- Section/heading (if available)
- Chunk position in document
- Dense score (cosine similarity)
- BM25 score (keyword match)
- Rerank score (cross-encoder)
- Retrieval method (dense/BM25/hybrid)

**Debug Panel Display:**
```
Chunk 1 [doc_0042_2.txt] - Score: 0.87
├─ Dense: 0.82
├─ BM25: 0.15
├─ Rerank: 0.87
└─ Method: hybrid
   "Title: Cricket Rules
    Passage: The Leg Before Wicket (LBW) rule states..."
```

---

### Feature 19: Noise Robustness Testing

**Purpose:** Evaluate system performance under adversarial conditions

**Approach:** Inject distractor chunks into corpus
- Add N irrelevant documents (3-5 typical)
- Re-run queries
- Measure accuracy degradation

**Hypothesis:**
- Naive systems degrade significantly (distracted by noise)
- Hybrid + reranking + refusal should be robust

**Implementation:**
- **Module:** `benchmark/noise_injection.py`
- **Context Manager:** Temporarily modifies ChromaDB collection

**Usage:**
```bash
python benchmark/run_benchmark.py --systems mine --questions 40 --noise 3
```

**Metrics:**
- Refusal Accuracy under noise (0 vs 3 vs 5 distractors)
- Precision drop (false positives from noise)

**Results Format:**
```
| System      | 0 Distractors | 3 Distractors | 5 Distractors |
|-------------|---------------|---------------|---------------|
| Naive RAG   | 95%          | 65%           | 45%           |
| Your System | 95%          | 92%           | 88%           |
```

---

### Feature 20: Modular & Extensible Design

**Purpose:** Easy to swap components without breaking the system

**Modularity Principles:**
1. **Single Responsibility** - Each module has one job
2. **Interface Contracts** - Clear input/output types
3. **Dependency Injection** - Pass dependencies explicitly
4. **No Framework Lock-in** - Can replace any component

**Example: Swapping Vector Store**
```python
# Current: ChromaDB
from src.vectorstore.store import VectorStore

# To switch to Pinecone/Weaviate/Qdrant:
# 1. Implement same interface in new module
# 2. Update imports in pipeline.py
# 3. No other code changes needed
```

**Extension Points:**
- **New Document Format:** Add parser in `loader.py`
- **New LLM Provider:** Add client in `generator.py`
- **New Reranking Model:** Update `reranker.py`
- **Custom Chunking:** Replace splitter in `chunker.py`
- **Additional Metrics:** Extend `metrics.py`

**No Breaking Changes Needed:**
- All components accessed via Python imports
- Type hints enforce contracts
- Pydantic settings handle new config

---

## 4. Technical Implementation

### 4.1 Project Structure

```
RAG system/
├── .env                          # Configuration
├── .env.example                  # Config template
├── requirements.txt              # Dependencies
│
├── src/                          # Core system
│   ├── config.py                 # Settings singleton
│   ├── pipeline.py               # Main orchestrator
│   ├── embeddings/
│   │   └── embedder.py           # Embedding model wrapper
│   ├── ingestion/
│   │   ├── loader.py             # Document parsing
│   │   └── chunker.py            # Text splitting
│   ├── vectorstore/
│   │   └── store.py              # ChromaDB wrapper
│   ├── retrieval/
│   │   ├── retriever.py          # Hybrid retrieval orchestrator
│   │   ├── bm25_index.py         # Keyword search
│   │   ├── reranker.py           # Cross-encoder reranking
│   │   └── query_rewriter.py     # Optional query expansion
│   └── generation/
│       ├── generator.py          # LLM answer generation
│       └── faithfulness.py       # Optional judge
│
├── app/
│   └── streamlit_app.py          # Dark mode UI
│
├── scripts/
│   ├── ingest.py                 # CLI: Document ingestion
│   └── query.py                  # CLI: Question answering
│
├── benchmark/                    # Evaluation framework
│   ├── benchmark_config.py       # Benchmark-specific config
│   ├── run_benchmark.py          # Main orchestrator
│   ├── score_custom.py           # Rule-based metrics
│   ├── score_ragas_equiv.py      # LLM judge metrics
│   ├── generate_report.py        # Report generator
│   ├── noise_injection.py        # Robustness testing
│   ├── groq_client.py            # Groq API with key rotation
│   ├── datasets/
│   │   ├── prepare_dataset.py    # RAGBench downloader
│   │   ├── ragbench_prepared.json # Prepared questions
│   │   └── corpus/               # 600 text documents
│   ├── systems/
│   │   ├── run_naive_rag.py      # Baseline A
│   │   ├── run_langchain_rag.py  # Baseline B
│   │   ├── run_llamaindex_rag.py # Baseline C
│   │   └── run_my_system.py      # Your system
│   └── results/
│       ├── scores.csv            # Metrics history
│       ├── benchmark_report.md   # Generated report
│       └── raw_outputs/          # Per-system results
│
├── data/
│   └── chroma/                   # Live ChromaDB storage
│
├── docs/
│   └── raw/                      # Drop documents here
│
└── tests/                        # Unit + integration tests
    ├── conftest.py
    ├── test_loader.py
    ├── test_chunker.py
    └── test_pipeline.py
```

### 4.2 Key Dependencies

**Core Libraries:**
```
chromadb>=0.5                    # Vector database
sentence-transformers>=3.0       # Embeddings
rank-bm25>=0.2                   # Keyword search
FlagEmbedding>=1.2               # Reranker
torch>=2.3                       # ML backend
```

**LLM Providers:**
```
groq>=1.4                        # Fast inference
anthropic>=0.30                  # Claude
openai>=1.35                     # GPT
```

**Document Processing:**
```
pypdf>=4.3                       # PDF parsing
python-docx>=1.1                 # Word docs
beautifulsoup4>=4.12             # HTML parsing
langchain-text-splitters>=0.2    # Chunking
```

**UI & CLI:**
```
streamlit>=1.36                  # Web UI
typer>=0.12                      # CLI framework
rich>=13.7                       # Terminal formatting
```

**Configuration:**
```
pydantic>=2.7                    # Settings validation
python-dotenv>=1.0               # .env parsing
```

**Testing:**
```
pytest>=8.2                      # Test framework
pytest-mock>=3.14                # Mocking
```

### 4.3 Data Models

**Citation:**
```python
@dataclass
class Citation:
    chunk_id: str
    source: str
    page: Optional[int]
    score: float
    text: str
```

**AnswerResult:**
```python
@dataclass
class AnswerResult:
    text: str
    sources: List[str]
    chunks: List[dict]
    citations: List[Citation]
    latency_s: float
    refused: bool
    faithfulness: Optional[float] = None
```

**Document:**
```python
@dataclass
class Document:
    content: str
    metadata: Dict[str, Any]
    source: str
```

---

## 5. Benchmarking Framework

### 5.1 Dataset Preparation

**Source Dataset:** RAGBench (`rungalileo/ragbench`)
- Public benchmark for RAG evaluation
- Multiple subsets (covidqa, techqa, finqa)
- Ground truth sources per question

**Preparation Steps:**
1. Download from Hugging Face
2. Extract questions + metadata
3. Split source documents into chunks
4. Ingest into separate ChromaDB collection
5. Save prepared JSON

**Command:**
```bash
python benchmark/datasets/prepare_dataset.py
```

**Output:** `benchmark/datasets/ragbench_prepared.json`

### 5.2 Baseline Systems

**Naive RAG:**
- Dense-only retrieval
- No reranking
- No refusal mechanism
- Same LLM as your system

**LangChain RetrievalQA:**
- Default framework configuration
- ChromaDB retriever
- No customization

**LlamaIndex VectorStoreIndex:**
- Default framework configuration
- ChromaDB backend
- Standard query engine

**Your System:**
- Full hybrid pipeline
- All features enabled

### 5.3 Running Benchmarks

**Full Comparison:**
```bash
python benchmark/run_benchmark.py \
  --systems naive,langchain,llamaindex,mine \
  --questions 50
```

**Fast Test (No LLM Judge):**
```bash
python benchmark/run_benchmark.py \
  --systems naive,mine \
  --questions 40 \
  --no-llm-judge
```

**Noise Robustness:**
```bash
python benchmark/run_benchmark.py \
  --systems mine \
  --questions 40 \
  --noise 3
```

### 5.4 Metrics Explanation

**Recall@5:**
```python
# For each question:
found = set(retrieved_sources[:5]) & set(expected_sources)
recall = len(found) / len(expected_sources)

# Aggregate:
recall_at_5 = mean(recalls)
```

**MRR (Mean Reciprocal Rank):**
```python
# For each question:
rank = position of first correct source (1-indexed)
rr = 1 / rank if found else 0

# Aggregate:
mrr = mean(rr)
```

**Faithfulness (RAGAS):**
```python
# LLM judges if answer claims are supported by context
# Returns score [0, 1]
# 1.0 = all claims grounded
# 0.0 = all claims hallucinated
```

**Answer Relevancy (RAGAS):**
```python
# LLM judges if answer addresses the question
# Returns score [0, 1]
# 1.0 = directly answers
# 0.0 = off-topic or refuses incorrectly
```

**Refusal Accuracy:**
```python
# For each question:
correct = (system_refused == should_refuse)

# Aggregate:
refusal_acc = percentage correct
```

### 5.5 Report Generation

**Automatic Report:**
```bash
python benchmark/generate_report.py
```

**Output:** `benchmark/results/benchmark_report.md`

**Contains:**
- Main comparison table
- Noise robustness sub-table (if run)
- Resume-ready summary sentence
- Metric definitions
- Methodology notes

---

## 6. Setup & Deployment

### 6.1 Prerequisites

**System Requirements:**
- Python 3.11+
- 8GB RAM minimum (16GB recommended)
- 10GB disk space
- (Optional) NVIDIA GPU with CUDA for acceleration

**API Keys:**
- Groq API key (free tier: 100k tokens/day)
- OR OpenAI API key ($5 minimum credit)
- OR Anthropic API key ($5 minimum credit)

### 6.2 Installation Steps

**Step 1: Clone Repository**
```bash
git clone <your-repo-url>
cd "RAG system"
```

**Step 2: Create Virtual Environment**
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python -m venv .venv
source .venv/bin/activate
```

**Step 3: Install Dependencies**
```bash
pip install -r requirements.txt
```

**Optional: GPU Support**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

**Step 4: Configure Environment**
```bash
copy .env.example .env
# Edit .env with your API keys
```

**Step 5: Ingest Documents**
```bash
# Add documents to docs/raw/
python scripts/ingest.py docs/raw/
```

**Step 6: Test Query**
```bash
python scripts/query.py "Your test question here"
```

### 6.3 Deployment Options

**Option 1: Streamlit App (Local)**
```bash
streamlit run app/streamlit_app.py
```
Access: http://localhost:8501

**Option 2: Streamlit Cloud (Free)**
1. Push to GitHub
2. Connect to Streamlit Cloud
3. Add secrets (API keys) in dashboard
4. Deploy

**Option 3: Docker (Self-Hosted)**
```dockerfile
# Create Dockerfile:
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["streamlit", "run", "app/streamlit_app.py"]
```

**Option 4: API Service (Flask/FastAPI)**
```python
# Create api.py:
from fastapi import FastAPI
from src.pipeline import RAGPipeline

app = FastAPI()
pipeline = RAGPipeline()

@app.post("/query")
def query(question: str):
    result = pipeline.query(question)
    return result
```

---

## 7. Configuration Guide

### 7.1 Essential Settings

**Minimum Required:**
```bash
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_key_here
EMBED_MODEL=BAAI/bge-base-en-v1.5
CHROMA_PATH=./data/chroma
```

### 7.2 Performance Tuning

**For Speed:**
```bash
EMBED_DEVICE=cuda           # Use GPU
RETRIEVAL_MODE=dense        # Skip BM25
ENABLE_QUERY_REWRITE=false  # Skip rewriting
FAITHFULNESS_CHECK=false    # Skip judge
```

**For Accuracy:**
```bash
RETRIEVAL_MODE=hybrid       # Use BM25 + dense
TOP_K=10                    # More context
RERANK_THRESHOLD=0.1        # Filter low scores
REFUSAL_THRESHOLD=0.4       # Conservative refusal
```

**For Cost Savings:**
```bash
LLM_PROVIDER=groq           # Cheapest
GROQ_MODEL=llama-3.1-8b-instant  # Smaller model
TOP_K=3                     # Less context
```

### 7.3 Quality Gates

**Conservative (Fewer Hallucinations):**
```bash
REFUSAL_THRESHOLD=0.5       # Refuse more often
RERANK_THRESHOLD=0.2        # Filter weak chunks
FAITHFULNESS_CHECK=true     # Enable judge
```

**Balanced (Recommended):**
```bash
REFUSAL_THRESHOLD=0.3
RERANK_THRESHOLD=0.0
FAITHFULNESS_CHECK=false
```

**Aggressive (More Answers):**
```bash
REFUSAL_THRESHOLD=0.0       # Never refuse
RERANK_THRESHOLD=0.0        # Keep all chunks
TOP_K=10                    # More context
```

---

## 8. Usage Examples

### 8.1 Basic Query (CLI)

```bash
python scripts/query.py "What is the LBW rule in cricket?"
```

**Output:**
```
Answer:
LBW (Leg Before Wicket) is a method of dismissal where the umpire 
judges that the ball would have hit the stumps [CHUNK_1]. The batsman 
is out if their leg prevents the ball from hitting the wicket [CHUNK_3].

Sources:
[CHUNK_1] cricket_rules.pdf · page 12 · LBW Rule Section
[CHUNK_3] cricket_rules.pdf · page 13 · LBW Conditions

Latency: 1.8 seconds
```

### 8.2 Debug Mode (CLI)

```bash
python scripts/query.py "What is LBW?" --debug
```

**Additional Output:**
```
Retrieved Chunks (5):
1. [0.87] cricket_rules.pdf · p12
   "Title: LBW Rule\nPassage: Leg Before Wicket..."
   
2. [0.82] cricket_guide.md
   "## LBW Dismissal\nThe umpire..."
...
```

### 8.3 Batch Processing

```python
from src.pipeline import RAGPipeline

pipeline = RAGPipeline()

questions = [
    "What is the LBW rule?",
    "How many players in cricket?",
    "What is a googly?"
]

for q in questions:
    result = pipeline.query(q)
    print(f"Q: {q}\nA: {result.text}\n")
```

### 8.4 Streamlit UI Usage

1. **Launch:** `streamlit run app/streamlit_app.py`
2. **Enter query** in text input
3. **Adjust parameters** in sidebar:
   - Retrieval mode (hybrid/dense)
   - Top-k chunks
   - Refusal threshold
4. **Click "Ask"**
5. **View answer** with citations
6. **Expand debug panel** to see retrieved chunks
7. **Check query history** in sidebar

---

## 9. Troubleshooting

### 9.1 Common Issues

**Issue: "ChromaDB collection not found"**
```bash
# Solution: Ingest documents first
python scripts/ingest.py docs/raw/
```

**Issue: "Rate limit exceeded"**
```bash
# Solution 1: Wait for reset (daily limit)
# Solution 2: Switch to smaller model
GROQ_MODEL=llama-3.1-8b-instant

# Solution 3: Add backup API keys
GROQ_API_KEY2=gsk_...
GROQ_API_KEY3=gsk_...
```

**Issue: "Out of memory" (GPU)**
```bash
# Solution: Use CPU for reranker
RERANK_DEVICE=cpu

# Or disable GPU entirely
EMBED_DEVICE=cpu
```

**Issue: "No chunks retrieved"**
```bash
# Check 1: Verify documents ingested
ls data/chroma/

# Check 2: Increase top-k
TOP_K=10

# Check 3: Lower thresholds
RERANK_THRESHOLD=0.0
REFUSAL_THRESHOLD=0.0
```

**Issue: "Benchmark permission error"**
```bash
# Solution: Close scores.csv if open in Excel
# Then re-run benchmark
```

### 9.2 Debug Checklist

1. ✅ Check `.env` file exists and has valid API keys
2. ✅ Verify ChromaDB collection has documents
3. ✅ Test embedder works: `python -c "from src.embeddings.embedder import Embedder; e = Embedder(); print(e.embed_text('test'))"`
4. ✅ Test LLM connection: `python -c "from src.generation.generator import Generator; g = Generator(); print(g.test_connection())"`
5. ✅ Check logs for detailed error messages
6. ✅ Try query with `--debug` flag

### 9.3 Performance Optimization

**Slow Embedding:**
```bash
# Enable GPU
EMBED_DEVICE=cuda

# Reduce chunk overlap
CHUNK_OVERLAP=40

# Use smaller embedding model
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

**Slow Reranking:**
```bash
# Reduce candidate pool
HYBRID_TOP_K=10

# Reduce final top-k
RERANK_TOP_N=3

# Or disable reranking
# (Comment out reranker step in retriever.py)
```

**High Latency:**
```bash
# Use faster LLM
LLM_PROVIDER=groq
GROQ_MODEL=llama-3.1-8b-instant

# Reduce context
TOP_K=3

# Disable optional features
ENABLE_QUERY_REWRITE=false
FAITHFULNESS_CHECK=false
```

---

## 10. Future Enhancements

### 10.1 Planned Features

**Multi-Modal Support:**
- Image ingestion (OCR + vision models)
- Table extraction from PDFs
- Chart/graph understanding

**Advanced Retrieval:**
- Parent-child chunking
- Hypothetical document embeddings (HyDE)
- Query decomposition for multi-hop

**Quality Improvements:**
- Active learning from user feedback
- A/B testing framework
- Automated prompt optimization

**Production Features:**
- User authentication
- Multi-tenancy (separate collections per user)
- Audit logging
- Rate limiting
- Caching layer (Redis)

### 10.2 Scalability Roadmap

**Current Limits:**
- ~10k documents
- Single-machine deployment
- No load balancing

**Future Scaling:**
- Distributed ChromaDB (Kubernetes)
- Async query processing (Celery)
- Horizontal scaling (load balancer)
- Document sharding
- Embedding caching

### 10.3 Integration Opportunities

**Slack Bot:**
- Real-time Q&A in Slack workspace
- Threaded conversations
- Private channels for sensitive docs

**Microsoft Teams:**
- Teams app integration
- SharePoint document sync

**API Gateway:**
- RESTful API with FastAPI
- WebSocket for streaming responses
- GraphQL endpoint

**Enterprise Features:**
- SSO integration (SAML/OAuth)
- RBAC (role-based access control)
- Document access policies
- Encryption at rest and in transit

---

## Appendix A: Glossary

**RAG (Retrieval-Augmented Generation):**
Pattern where LLM answers are grounded in retrieved documents rather than parametric memory alone.

**Dense Retrieval:**
Using neural embeddings (vectors) to find semantically similar documents.

**Sparse Retrieval:**
Using keyword matching (BM25, TF-IDF) to find documents with exact term overlap.

**Hybrid Retrieval:**
Combining dense + sparse retrieval for best-of-both-worlds.

**RRF (Reciprocal Rank Fusion):**
Algorithm to merge multiple ranked lists by combining reciprocal ranks.

**Cross-Encoder:**
Model architecture that scores query-document pairs directly (vs bi-encoder which embeds separately).

**Reranking:**
Second-stage ranking using a more powerful model to re-order retrieved candidates.

**Grounding:**
Ensuring LLM responses are supported by provided context (no external knowledge).

**Refusal:**
System explicitly saying "I don't know" when context is insufficient.

**Chunk:**
Segment of a document (typically 400-800 tokens) suitable for embedding and retrieval.

**Embedding:**
Dense vector representation of text (typically 768 or 1536 dimensions).

**RAGAS:**
RAG Assessment framework - set of metrics for evaluating RAG systems.

**Faithfulness:**
RAGAS metric measuring if answer claims are supported by context.

**Context Precision:**
RAGAS metric measuring if retrieved chunks are relevant to the question.

---

## Appendix B: References

**Papers:**
- RAGAS: Es et al., 2023, arXiv:2309.15217
- RAG: Lewis et al., 2020, arXiv:2005.11401
- RGB Benchmark: Chen et al., 2024
- BM25: Robertson & Walker, 1994

**Models:**
- BGE Embeddings: https://huggingface.co/BAAI/bge-base-en-v1.5
- BGE Reranker: https://huggingface.co/BAAI/bge-reranker-base
- Llama 3: Meta, 2024

**Tools:**
- ChromaDB: https://www.trychroma.com/
- Sentence Transformers: https://sbert.net/
- Streamlit: https://streamlit.io/

**Benchmarks:**
- RAGBench: https://huggingface.co/datasets/rungalileo/ragbench
- Natural Questions: Kwiatkowski et al., 2019

---

## Appendix C: Contact & Support

**Project Maintainer:** Mayank  
**Created:** August 2026  
**Last Updated:** August 2026  

**For Questions:**
- Technical issues: [Create GitHub issue]
- Feature requests: [GitHub discussions]
- General inquiries: [Email/Slack]

---

**Document Version:** 1.0  
**Total Pages:** 42  
**Last Modified:** 2026-08-16

---

*End of Knowledge Transfer Document*
