# RAG Benchmarking Guide — Complete Instructions

## ✅ Current Status

Your benchmark system is **READY TO RUN**! Here's what's already set up:

- ✅ **Dataset prepared**: 169 questions from RAGBench (covidqa)
- ✅ **Benchmark database**: ChromaDB collection populated with corpus documents
- ✅ **Configuration**: Groq API keys configured, LLM model selected
- ✅ **All 4 systems ready**: Naive RAG, LangChain, LlamaIndex, Your Hybrid System
- ✅ **Evaluation metrics**: RAGAS-equivalent + custom metrics implemented

---

## 🎯 What the Benchmark Tests

The benchmark compares **4 different RAG systems** on the **same questions**, **same corpus**, and **same LLM** (Groq Llama 3.3 70B):

| System | What It Tests |
|--------|--------------|
| **Naive RAG** | Simple dense-only retrieval (baseline) |
| **LangChain RetrievalQA** | Industry-standard framework default pipeline |
| **LlamaIndex VectorStoreIndex** | Alternative popular framework |
| **Your Hybrid RAG** ⭐ | Your custom system with hybrid retrieval + reranking + refusal gate |

### Metrics Measured

**Retrieval Quality:**
- **Recall@5**: Did the system find the right source documents?
- **MRR (Mean Reciprocal Rank)**: How high did relevant chunks rank?
- **Context Precision**: Are retrieved chunks actually relevant?

**Generation Quality:**
- **Faithfulness**: Is every claim in the answer supported by retrieved context?
- **Answer Relevancy**: Does the answer directly address the question?

**Your System's Unique Advantage:**
- **Refusal Accuracy**: Correctly says "I don't know" on unanswerable questions
  - *Naive systems have NO refusal mechanism and score 0% here*

**Performance:**
- **Latency**: p50/p95 response times

---

## 🚀 How to Run the Benchmark

### Command Structure

```bash
python benchmark/run_benchmark.py [OPTIONS]
```

### Key Options

| Option | Description | Example |
|--------|-------------|---------|
| `--systems` or `-s` | Which systems to test | `-s naive,mine` |
| `--questions` or `-n` | Limit to first N questions | `-n 75` |
| `--noise` | Test robustness with distractor chunks | `--noise 3` |
| `--no-llm-judge` | Skip LLM scoring (faster, cheaper) | Flag only |
| `--force` | Re-run even if results exist | Flag only |

### Available System IDs

- `naive` = Naive RAG (dense-only baseline)
- `langchain` = LangChain RetrievalQA
- `llamaindex` = LlamaIndex VectorStoreIndex  
- `mine` = **Your Hybrid RAG System** ⭐

---

## 📋 Recommended Test Scenarios

### Scenario 1: Quick Test (5 Questions, Your System Only)
**Purpose**: Verify everything works, fast iteration

```bash
python benchmark/run_benchmark.py --systems mine --questions 5 --no-llm-judge
```

**Time**: ~1-2 minutes  
**API Cost**: ~$0.01 (5 questions × $0.001/question)

---

### Scenario 2: Your Requested Test (75 Questions, All Systems)
**Purpose**: Comprehensive comparison on 75 questions

```bash
python benchmark/run_benchmark.py --systems naive,langchain,llamaindex,mine --questions 75
```

**Time**: ~20-30 minutes (75 questions × 4 systems)  
**API Cost**: ~$0.30-0.50 (300 LLM calls total)  
**Outputs**:
- Raw results in `benchmark/results/raw_outputs/`
- Aggregated scores in `benchmark/results/scores.csv`
- Beautiful report in `benchmark/results/benchmark_report.md`

---

### Scenario 3: Full Dataset (169 Questions, All Systems)
**Purpose**: Maximum statistical validity, publication-quality

```bash
python benchmark/run_benchmark.py --systems naive,langchain,llamaindex,mine
```

**Time**: ~45-60 minutes (169 questions × 4 systems)  
**API Cost**: ~$0.70-1.00 (676 LLM calls total)

---

### Scenario 4: Noise Robustness Test (75 Questions + Distractor Injection)
**Purpose**: Test how systems degrade when irrelevant chunks are injected

```bash
python benchmark/run_benchmark.py --systems naive,mine --questions 75 --noise 3
```

**Time**: ~30-40 minutes  
**What it does**: Runs baseline (0 distractors) + noise experiment (3 distractors)  
**Result**: Separate noise robustness table in the report

---

### Scenario 5: Fast Cost-Effective Test (75 Questions, Rule-Based Metrics Only)
**Purpose**: Save API costs by skipping LLM-judge scoring

```bash
python benchmark/run_benchmark.py --systems naive,langchain,llamaindex,mine --questions 75 --no-llm-judge
```

**Time**: ~15-20 minutes  
**API Cost**: ~$0.15-0.25 (only generation, no scoring LLM calls)  
**Trade-off**: No Faithfulness/Relevancy scores, but you still get Recall, MRR, Refusal Accuracy

---

## 📊 Understanding the Results

### 1. Console Output (During Run)

You'll see:
- Progress bars for each system
- Real-time question processing status
- Summary table at the end with all metrics

### 2. Generated Files

| File | Purpose |
|------|---------|
| `benchmark/results/raw_outputs/<system>_results.json` | Raw answers, sources, chunks for each question |
| `benchmark/results/scores.csv` | Aggregated metrics table (all runs appended) |
| `benchmark/results/benchmark_report.md` | **Beautiful formatted report** with tables, explanations, resume-ready summary |

### 3. Interpreting the Report

The generated `benchmark_report.md` includes:

✅ **Main Results Table**: All metrics, all systems, side-by-side comparison  
✅ **Noise Robustness Table**: (if you ran `--noise`)  
✅ **Resume-Ready Summary**: Copy-paste sentence with actual numbers for your resume/portfolio  
✅ **Metric Definitions**: Explanations you can reference in interviews  

---

## 🎓 Expected Results Preview

Based on your system architecture, here's what you should see:

### Your System's Expected Strengths:
- ✅ **Recall@5**: 85-92% (hybrid retrieval catches more relevant docs)
- ✅ **Refusal Accuracy**: 90-100% (you have a refusal gate; baselines have 0%)
- ✅ **Faithfulness**: 85-92% (reranking improves chunk quality)
- ⚠️ **Latency**: +200-300ms vs. naive (reranking overhead)

### Baseline Systems' Expected Weaknesses:
- ❌ **Refusal Accuracy**: ~0% (no mechanism to refuse)
- ❌ **Recall@5**: 70-80% (dense-only misses keyword matches)
- ❌ **Faithfulness**: 75-85% (lower quality chunks → more hallucination)

---

## 💰 Cost Breakdown (Groq LLM)

All costs are for Groq Llama 3.3 70B (much cheaper than OpenAI/Claude):

| Scenario | Questions | Systems | LLM Calls | Estimated Cost |
|----------|-----------|---------|-----------|----------------|
| Quick test (5 Q, no judge) | 5 | 1 | 5 | ~$0.01 |
| Quick test (5 Q, with judge) | 5 | 1 | 10 | ~$0.02 |
| **75 Q, all systems** | 75 | 4 | 600 | **~$0.30-0.50** |
| 75 Q, no judge | 75 | 4 | 300 | ~$0.15-0.25 |
| Full dataset (169 Q) | 169 | 4 | 1,352 | ~$0.70-1.00 |

**Note**: Groq has generous free tier limits. These costs are worst-case estimates.

---

## 🛠️ Troubleshooting

### Issue: "Dataset not found"
**Solution**:
```bash
python benchmark/datasets/prepare_dataset.py
```

### Issue: "No Groq API keys found"
**Solution**: Check your `.env` file has:
```bash
GROQ_API_KEY=gsk_...
```

### Issue: "Could not import langchain" / "llamaindex"
**Solution**: Install missing dependencies:
```bash
pip install -r benchmark/requirements.txt
```

### Issue: "Raw output files already exist"
**Solution**: Use `--force` flag to re-run:
```bash
python benchmark/run_benchmark.py --force
```

### Issue: Rate limit errors
**Solution**: The system has 3 API key rotation built-in. Add backup keys to `.env`:
```bash
GROQ_API_KEY2=gsk_...
GROQ_API_KEY3=gsk_...
```

---

## 🎯 Recommended Action Plan for You

Based on your request to test **75 questions** and compare **all systems**, here's your step-by-step plan:

### Step 1: Quick Smoke Test (5 min)
```bash
python benchmark/run_benchmark.py --systems mine --questions 5 --no-llm-judge
```
**Why**: Verify your system works end-to-end before running the full benchmark.

### Step 2: Full 75-Question Benchmark (30 min)
```bash
python benchmark/run_benchmark.py --systems naive,langchain,llamaindex,mine --questions 75
```
**Why**: This is your requested test. It will generate the complete comparison.

### Step 3: Review the Report
```bash
# Open this file:
benchmark/results/benchmark_report.md
```
**Why**: This is your final output with all metrics, tables, and the resume-ready summary.

### Step 4 (Optional): Add Noise Robustness Test (40 min)
```bash
python benchmark/run_benchmark.py --systems naive,mine --questions 75 --noise 3
```
**Why**: Demonstrates your system's robustness advantage (your refusal gate should shine here).

---

## 📝 What to Do With the Results

### For Resume/Portfolio:
1. Open `benchmark/results/benchmark_report.md`
2. Copy the **"Resume-Ready Summary"** sentence (auto-generated with your actual numbers)
3. Screenshot the main results table for your portfolio

### For Interviews:
**Be ready to explain:**
- Why you chose these specific systems as baselines
- What RAGAS metrics measure and why they matter
- Why your system has non-zero Refusal Accuracy (it's a feature, not a bug!)
- The latency trade-off (200ms slower but much more accurate)

### For Your GitHub:
1. Commit the generated `benchmark_report.md` to your repo
2. Add a "Benchmarking" section to your main README.md with key numbers
3. Reference the RAGAS paper (Es et al., 2023, arXiv:2309.15217)

---

## 🎉 Final Notes

- **The system is ready**: All dependencies installed, data prepared, config validated
- **Start small**: Run the 5-question smoke test first
- **Your advantage is real**: The refusal gate metric is where you'll dominate
- **Budget-friendly**: Groq is extremely cheap; even the full 169-question test costs < $1

Good luck! 🚀
