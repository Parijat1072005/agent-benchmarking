# Agent Benchmarking — Simple RAG vs Agentic RAG

Benchmarking two AI agent architectures on **1000 SQuAD v1.1 questions**
using open-source LLMs (Llama 3, Qwen) served via the **Groq API** (free tier).

---

## Architecture

| | SimpleRAG | AgenticRAG |
|---|---|---|
| **Retrieval** | Single FAISS lookup | LLM-driven tool calling |
| **LLM Calls** | 1 per query | 1–4 per query (loop) |
| **Self-correction** | ✗ | ✓ |
| **Query Refinement** | ✗ | ✓ |

Full architecture diagram: [`ARCHITECTURE.md`](ARCHITECTURE.md)

---

## Results (preview)

See [`evaluation/BENCHMARK_REPORT.md`](evaluation/BENCHMARK_REPORT.md) for full results after running.

---

## Setup

### 1. Clone
```bash
git clone https://github.com/YOUR_USERNAME/agent-benchmarking
cd agent-benchmarking
```

### 2. Create virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment
```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
# Get a free key at: https://console.groq.com
```

### 5. Download NLTK data (one-time)
```bash
python -c "import nltk; nltk.download('punkt')"
```

---

## Running the Benchmark
```bash
# Full benchmark (1000 queries, both agents) — ~40 mins on free tier
python main.py

# Quick smoke test (50 queries)
python main.py --queries 50

# Run only Simple RAG
python main.py --agent simple

# Run only Agentic RAG
python main.py --agent agentic

# Skip LLM judge (faster, no judge API calls)
python main.py --skip-judge

# Force re-download dataset + rebuild index
python main.py --force-reload
```

---

## Project Structure
```
agent-benchmarking/
├── src/
│   ├── agents/
│   │   ├── base.py           # Shared base class + Groq client
│   │   ├── simple_rag.py     # Single-shot RAG
│   │   └── agentic_rag.py    # Tool-calling agentic loop
│   ├── benchmark/
│   │   └── runner.py         # Rate-limited runner with resume
│   ├── data/
│   │   ├── loader.py         # SQuAD dataset loader + cache
│   │   └── preprocessor.py   # FAISS index builder + retrieval
│   ├── evaluation/
│   │   ├── metrics.py        # EM, F1, ROUGE-L, Retrieval Hit
│   │   ├── llm_judge.py      # LLM-as-a-Judge (Groq)
│   │   └── report.py         # Markdown report writer
│   └── visualization/
│       └── charts.py         # All matplotlib/seaborn charts
├── data/                     # Raw data (gitignored)
├── evaluation/               # Results + charts + report
├── config.py                 # Central config (env-driven)
├── main.py                   # Pipeline entry point
├── requirements.txt
├── .env.example
├── README.md
└── ARCHITECTURE.md
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | *(required)* | Free key from console.groq.com |
| `GENERATION_MODEL` | `llama-3.1-8b-instant` | Model for agent responses |
| `JUDGE_MODEL` | `llama-3.3-70b-versatile` | Model for LLM judge |
| `NUM_QUERIES` | `1000` | Queries to benchmark |
| `TOP_K` | `3` | Passages retrieved per query |
| `BATCH_SIZE` | `5` | Runner batch size |

---

## Dataset

- **Source**: SQuAD v1.1 validation split (HuggingFace `datasets`)
- **Size**: 10,570 total Q&A pairs; we sample 1,000
- **Corpus**: ~2,067 unique Wikipedia passages used as retrieval knowledge base
- **Preprocessing**: Deduplication of passages, random seed sampling for reproducibility

---

## Metrics

| Metric | Type | Description |
|---|---|---|
| Exact Match | Quantitative | Normalised string equality |
| Token F1 | Quantitative | Token overlap with gold answer |
| ROUGE-L | Quantitative | Longest common subsequence |
| Retrieval Hit | Quantitative | Gold passage retrieved? |
| Correctness | LLM Judge | Factual accuracy (0–3) |
| Completeness | LLM Judge | Coverage of key info (0–3) |
| Reasoning | LLM Judge | Logical quality (0–3) |