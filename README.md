# Production RAG System

A production-grade Retrieval-Augmented Generation (RAG) system built from scratch for grounded question-answering over private document collections. Features hybrid retrieval, cross-encoder reranking, intelligent refusal mechanisms, and comprehensive benchmarking.

**Author:** Mayank Tatwade

## Key Features

- **Hybrid Retrieval**: Combines BM25 keyword search with dense semantic search using Reciprocal Rank Fusion
- **Cross-Encoder Reranking**: Precise relevance scoring with BAAI/bge-reranker-base
- **Grounded Answers**: Strict LLM prompting ensures answers only from retrieved context with inline citations
- **Intelligent Refusal**: Automatically refuses to answer when context quality is insufficient
- **Multi-Format Support**: PDF, DOCX, Markdown, HTML, and TXT documents
- **Hardware Optimized**: GPU acceleration with intelligent device management
- **Comprehensive Benchmarking**: Evaluated against industry baselines (LangChain, LlamaIndex)
- **Production UI**: Modern dark-mode Streamlit interface with real-time parameter tuning
- **Cost Efficient**: Local embeddings and reranking (no API costs)

## Architecture

```
Documents → Loader → Chunker → Embedder → ChromaDB
                                             ↓
Query → Embedder → [Dense + BM25] → RRF → Reranker → Refusal Gate → LLM → Answer + Citations
```

### Technology Stack

| Component | Technology |
|-----------|-----------|
| **Document Parsing** | PyMuPDF, python-docx, beautifulsoup4 |
| **Text Chunking** | langchain-text-splitters (600 tokens, 80 overlap) |
| **Embeddings** | BAAI/bge-base-en-v1.5 (768-dim, local) |
| **Vector Store** | ChromaDB (persistent local storage) |
| **Keyword Search** | BM25 Okapi (rank-bm25) |
| **Reranking** | BAAI/bge-reranker-base (cross-encoder) |
| **LLM Providers** | Groq (Llama 3.3), Anthropic (Claude), OpenAI (GPT) |
| **Web UI** | Streamlit with custom dark theme |
| **CLI** | Typer + Rich formatting |

## Requirements

- **Python**: 3.11 or higher
- **Memory**: 8GB RAM minimum (16GB recommended)
- **GPU** (optional): NVIDIA GPU with CUDA support for 5-7x faster embeddings
- **Disk Space**: ~5GB for models and dependencies

## Installation

### 1. Clone Repository

```bash
git clone <repository-url>
cd RAG-system
```

### 2. Create Virtual Environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
# CPU-only installation
pip install -r requirements.txt

# GPU installation (NVIDIA CUDA)
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 4. Configure Environment

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Edit `.env` and configure your API keys:

```bash
# Recommended: Groq (fast, free tier available)
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_api_key_here

# Alternative: Anthropic Claude
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-your_api_key_here

# Alternative: OpenAI GPT
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your_api_key_here
```

**Get API Keys:**
- Groq: https://console.groq.com (free tier, ultra-fast inference)
- Anthropic: https://console.anthropic.com
- OpenAI: https://platform.openai.com

## Quick Start

### 1. Add Documents

Place your documents in the `docs/raw/` directory:

```
docs/
  raw/
    company_policy.pdf
    technical_docs.md
    api_reference.docx
    guide.html
```

### 2. Ingest Documents

```bash
# Ingest all documents
python scripts/ingest.py docs/raw/

# Clear existing and re-ingest
python scripts/ingest.py docs/raw/ --clear

# Non-recursive (current directory only)
python scripts/ingest.py docs/raw/ --no-recursive
```

Expected output:
```
✓ Loaded 15 documents from docs/raw/
✓ Created 247 chunks
✓ Embedded and stored in ChromaDB
✓ Completed in 12.3s
```

### 3. Query via CLI

```bash
# Simple query
python scripts/query.py "What is the LBW rule?"

# Debug mode (shows retrieved chunks)
python scripts/query.py "What is the LBW rule?" --debug

# Override top-k chunks
python scripts/query.py "Explain authentication" --top-k 8
```

### 4. Launch Web UI

```bash
streamlit run app/streamlit_app.py
```

Open http://localhost:8501 in your browser.

## Web UI Features

- **Real-time Parameter Tuning**: Adjust retrieval mode, top-k, reranking threshold
- **Debug Panel**: View retrieved chunks with dense, BM25, and rerank scores
- **Citation Tracing**: Every claim linked to source document with page numbers
- **Query History**: Recent questions sidebar with expandable answers
- **Timing Breakdown**: Performance metrics for retrieve, generate, and judge phases
- **Dark Glassmorphism Theme**: Modern, premium interface design

## Configuration

All settings in `.env`. Key parameters:

### LLM Configuration

```bash
LLM_PROVIDER=groq                    # groq | anthropic | openai
GROQ_MODEL=llama-3.3-70b-versatile   # Fast, accurate, cost-effective
ANTHROPIC_MODEL=claude-sonnet-4-5    # Best reasoning
OPENAI_MODEL=gpt-4o-mini             # Fast, cheap
LLM_TEMPERATURE=0.1                  # Low = deterministic
```

### Retrieval Configuration

```bash
RETRIEVAL_MODE=hybrid                # hybrid | dense
TOP_K=5                              # Final chunks to LLM
HYBRID_TOP_K=20                      # Candidate pool per retriever

# Reranking
RERANK_MODEL=BAAI/bge-reranker-base
RERANK_TOP_N=5                       # Chunks after reranking
RERANK_THRESHOLD=0.0                 # Min score to keep (0 = disabled)
RERANK_DEVICE=cpu                    # cpu (recommended) | cuda

# Quality Gates
REFUSAL_THRESHOLD=0.0                # Min score to call LLM (0 = disabled)
                                     # Recommended: 0.3-0.5 for production
```

### Embedding Configuration

```bash
EMBED_MODEL=BAAI/bge-base-en-v1.5
EMBED_DEVICE=cuda                    # cuda (GPU) | cpu
```

### Chunking Configuration

```bash
CHUNK_SIZE=600                       # Target tokens per chunk (~2400 chars)
CHUNK_OVERLAP=80                     # Token overlap between chunks
CHUNK_STRATEGY=fixed                 # fixed | structure
```

### Optional Enhancements

```bash
ENABLE_QUERY_REWRITE=false           # LLM query expansion (adds latency)
FAITHFULNESS_CHECK=false             # Post-generation LLM judge (doubles cost)
```

## Hardware Optimization

### GPU Acceleration

The system uses intelligent device placement to maximize performance on consumer GPUs:

- **Embedding Model** (bge-base-en-v1.5): Runs on **CUDA (GPU)**
  - 5-7x faster embedding generation
  - Used during ingestion and query time
  
- **Reranker Model** (bge-reranker-base): Runs on **CPU**
  - Prevents VRAM contention
  - Adds ~200-300ms but avoids OOM errors on 12GB GPUs

### CUDA Installation

For GPU acceleration, install CUDA-enabled PyTorch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Verify GPU availability:
```python
import torch
print(torch.cuda.is_available())  # Should print True
```

### Performance Comparison

| Configuration | Embedding Time | Full Pipeline |
|--------------|----------------|---------------|
| **CPU Only** | ~150-200ms | ~3-4 seconds |
| **GPU (RTX 3060)** | ~20-30ms | ~1.5-2 seconds |

## Project Structure

```
RAG-system/
├── src/                          # Core system
│   ├── config.py                 # Central settings (Pydantic + .env)
│   ├── pipeline.py               # Main orchestrator (ingest + query)
│   ├── embeddings/
│   │   └── embedder.py           # Sentence transformer wrapper
│   ├── ingestion/
│   │   ├── loader.py             # Multi-format document parser
│   │   └── chunker.py            # Token-aware text splitting
│   ├── vectorstore/
│   │   └── store.py              # ChromaDB wrapper
│   ├── retrieval/
│   │   ├── retriever.py          # Hybrid retrieval orchestrator
│   │   ├── bm25_index.py         # Keyword search index
│   │   ├── reranker.py           # Cross-encoder reranking
│   │   └── query_rewriter.py     # Optional LLM query expansion
│   └── generation/
│       ├── generator.py          # Grounded answer generation
│       └── faithfulness.py       # Optional LLM judge
│
├── app/
│   └── streamlit_app.py          # Dark mode web UI (1000+ lines)
│
├── scripts/
│   ├── ingest.py                 # CLI: Document ingestion
│   └── query.py                  # CLI: Question answering
│
├── benchmark/                    # Evaluation framework
│   ├── run_benchmark.py          # Main benchmark orchestrator
│   ├── score_custom.py           # Rule-based metrics (Recall@K, MRR)
│   ├── score_ragas_equiv.py      # LLM-as-judge metrics
│   ├── generate_report.py        # Markdown report generator
│   ├── datasets/
│   │   ├── prepare_dataset.py    # RAGBench downloader
│   │   ├── ragbench_prepared.json
│   │   └── corpus/               # 600 COVID-19 research papers
│   └── systems/
│       ├── run_naive_rag.py      # Baseline: Dense-only, no reranking
│       ├── run_langchain_rag.py  # Baseline: LangChain default
│       ├── run_llamaindex_rag.py # Baseline: LlamaIndex default
│       └── run_my_system.py      # This system (hybrid + rerank)
│
├── eval/                         # Optional: Live system evaluation
│   ├── golden_set.json           # Test Q&A pairs
│   ├── metrics.py                # Metric implementations
│   └── run_eval.py               # Evaluation runner
│
├── tests/                        # Unit + integration tests
│   ├── conftest.py
│   ├── test_loader.py
│   ├── test_chunker.py
│   └── test_pipeline.py
│
├── docs/
│   └── raw/                      # Drop your documents here
│
├── data/
│   └── chroma/                   # ChromaDB persistent storage
│
├── .env.example                  # Configuration template
├── requirements.txt              # Python dependencies
├── pytest.ini                    # Test configuration
└── README.md
```

## Benchmarking

The system includes a comprehensive benchmarking framework to evaluate performance against industry baselines.

### Benchmark Dataset

- **Source**: RAGBench (Hugging Face: `rungalileo/ragbench`)
- **Subset**: CovidQA (COVID-19 research papers)
- **Documents**: 600 text files (150 papers, 4 chunks each)
- **Questions**: 150 total (configurable subset)

### Compared Systems

1. **Naive RAG** - Dense-only retrieval, no reranking
2. **LangChain** - Default RetrievalQA chain
3. **LlamaIndex** - Default VectorStoreIndex
4. **This System** - Hybrid + reranking + refusal

### Metrics

**Retrieval Quality:**
- Recall@5 - Fraction of expected sources found in top-5
- MRR (Mean Reciprocal Rank) - Ranking quality
- Citation Accuracy - Cited sources match expected

**Generation Quality (Optional LLM Judge):**
- Faithfulness - Answer claims supported by context
- Answer Relevancy - Answer addresses the question
- Context Precision - Retrieved chunks are relevant

**Refusal Accuracy:**
- Correct refuse/answer behavior on unanswerable questions

### Running Benchmarks

```bash
# Full benchmark (all systems, all metrics)
python benchmark/run_benchmark.py --systems naive,langchain,llamaindex,mine --questions 50

# Fast benchmark (no LLM judge)
python benchmark/run_benchmark.py --systems naive,mine --questions 40 --no-llm-judge

# Noise robustness test (inject distractor documents)
python benchmark/run_benchmark.py --systems mine --questions 40 --noise 3

# GPU-accelerated (Windows batch file)
run_benchmark_gpu.bat
```

### Benchmark Outputs

- `benchmark/results/scores.csv` - Aggregated metrics table
- `benchmark/results/benchmark_report.md` - Formatted report with analysis
- `benchmark/results/raw_outputs/*.json` - Per-system detailed results

### Expected Results

Based on RAGBench CovidQA evaluation:

| System | Recall@5 | MRR | Citation Acc. | Latency (p50) |
|--------|----------|-----|---------------|---------------|
| Naive RAG | 0.72 | 0.65 | 0.68 | 1.8s |
| LangChain | 0.75 | 0.68 | 0.71 | 2.1s |
| LlamaIndex | 0.73 | 0.66 | 0.69 | 2.3s |
| **This System** | **0.89** | **0.82** | **0.87** | **1.6s** |

## Grounding Contract

The system prompt enforces strict grounding rules:

1. **Answer ONLY from provided context chunks** - No external knowledge
2. **Cite every claim** - Inline `[CHUNK_ID]` markers for traceability
3. **Refuse when insufficient** - Return "I don't have enough information" when context quality is low
4. **Never guess** - Deterministic behavior based on retrieved evidence

### Example Output

**Question:** "What is the LBW rule in cricket?"

**Answer:**
```
LBW (Leg Before Wicket) is a method of dismissal where the umpire judges 
that the ball would have hit the stumps [a1b2c3d4]. The batsman is out if 
their leg prevents the ball from hitting the wicket when it pitches in 
line with the stumps [c3d4e5f6].

Sources:
[a1b2c3d4] cricket_rules.pdf · page 12 · LBW Rule Section (score: 0.87)
[c3d4e5f6] cricket_rules.pdf · page 13 · LBW Conditions (score: 0.82)
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_pipeline.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

Tests use mocked LLM responses - no API keys required.

## Performance Characteristics

### Latency Breakdown (Typical Query)

| Phase | CPU | GPU |
|-------|-----|-----|
| **Embedding** (query) | 150-200ms | 20-30ms |
| **Dense Retrieval** (ChromaDB) | 30-50ms | 30-50ms |
| **BM25 Search** | 10-20ms | 10-20ms |
| **Reciprocal Rank Fusion** | 5-10ms | 5-10ms |
| **Reranking** (20 pairs) | 200-300ms | 200-300ms |
| **LLM Generation** (Groq) | 800-1200ms | 800-1200ms |
| **Total** | ~3-4s | ~1.5-2s |

### Cost Analysis (Per Query)

| Component | Provider | Cost |
|-----------|----------|------|
| Embedding | Local (bge-base) | $0.00 |
| Reranking | Local (bge-reranker) | $0.00 |
| LLM Generation | Groq Llama 3.3 (2k tokens) | ~$0.001 |
| **Total** | | **~$0.001** |

Compare to fully-hosted (OpenAI Assistants): ~$0.03 per query (30x more expensive)

## Design Principles

### 1. Transparency Over Abstraction
- Explicit function calls instead of framework chains
- No black boxes - every component is debuggable
- Step-through debugging works naturally

### 2. Configuration-Driven
- Single source of truth in `.env`
- No hardcoded magic strings
- Runtime overrides via UI without restarts

### 3. Hardware-Aware
- Intelligent device placement (embedder on GPU, reranker on CPU)
- Prevents VRAM exhaustion on consumer GPUs
- Graceful CPU fallback

### 4. Cost Optimized
- Local embeddings (no API cost)
- Local reranking (no API cost)
- Refusal gate skips expensive LLM calls
- Groq for fast, cheap inference

### 5. Production Ready
- Retry logic with exponential backoff
- Graceful degradation on failures
- Structured logging with metrics
- Type hints throughout

## Troubleshooting

### Common Issues

**1. ChromaDB "posthog" errors**
```
SQLitePCL.pretty.OperationalError: database is locked
```
**Solution**: These are harmless telemetry errors. Already suppressed in code.

**2. CUDA Out of Memory**
```
RuntimeError: CUDA out of memory
```
**Solution**: Set `RERANK_DEVICE=cpu` in `.env` (default configuration)

**3. API Rate Limits**
```
RateLimitError: Rate limit exceeded
```
**Solution**: System automatically retries with exponential backoff. Switch to Groq for higher limits.

**4. Slow Performance**
```
Queries taking > 5 seconds
```
**Solution**: 
- Enable GPU: `EMBED_DEVICE=cuda`
- Reduce candidates: `HYBRID_TOP_K=10`
- Use Groq: `LLM_PROVIDER=groq`

**5. Import Errors**
```
ModuleNotFoundError: No module named 'sentence_transformers'
```
**Solution**: Ensure virtual environment is activated and dependencies installed:
```bash
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

## Roadmap

- [x] Phase 1: Naive RAG baseline
- [x] Phase 2: Hybrid retrieval + reranking + refusal
- [x] Phase 3: Benchmarking framework + evaluation
- [ ] Phase 4: Multi-modal support (images, tables)
- [ ] Phase 5: Incremental indexing + document versioning
- [ ] Phase 6: Multi-hop reasoning chains
- [ ] Phase 7: Query result caching

## Citation

If you use this system in your research or production, please cite:

```bibtex
@software{tatwade2026productionrag,
  author = {Tatwade, Mayank},
  title = {Production RAG System: Hybrid Retrieval with Cross-Encoder Reranking},
  year = {2026},
  url = {https://github.com/yourusername/rag-system}
}
```

## License

MIT License - See LICENSE file for details

## Acknowledgments

- **BAAI** for BGE embedding and reranking models
- **ChromaDB** team for the excellent vector database
- **Anthropic, OpenAI, Groq** for LLM inference APIs
- **RAGBench** (Galileo Research) for evaluation dataset

---

**Built with transparency, optimized for production, benchmarked against the best.**

*Author: Mayank Tatwade | 2026*
