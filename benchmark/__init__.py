"""
RAG Benchmarking Suite
======================
Fully self-contained comparative benchmark module.

Does NOT modify any file in src/, eval/, or the root requirements.txt.
Uses a separate ChromaDB collection (bench_documents) and separate data
directory (benchmark/data/chroma_bench) — the live system is never touched.

Usage:
    python benchmark/datasets/prepare_dataset.py        # one-time setup
    python benchmark/run_benchmark.py --questions 5     # smoke test
    python benchmark/run_benchmark.py                   # full run
"""
