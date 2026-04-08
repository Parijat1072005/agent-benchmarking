# Architecture

## System Overview
```
┌─────────────────────────────────────────────────────────────┐
│                    Benchmark Pipeline                        │
│                                                             │
│  SQuAD Dataset ──► Loader ──► 1000 Queries                  │
│                      │                                      │
│                   Corpus ──► Embeddings ──► FAISS Index      │
│                                                             │
│          ┌──────────────────┬──────────────────┐            │
│          │   SimpleRAG      │   AgenticRAG      │            │
│          │                  │                  │            │
│          │ Query            │ Query            │            │
│          │   │              │   │              │            │
│          │ FAISS            │ LLM decides      │            │
│          │ Retrieve         │ tool to call     │            │
│          │   │              │   │              │            │
│          │ Prompt +         │ search() ──►     │            │
│          │ Context          │ FAISS            │            │
│          │   │              │   │              │            │
│          │ Groq LLM         │ refine?          │            │
│          │   │              │ loop up to 4x    │            │
│          │ Answer           │   │              │            │
│          │                  │ finalize()       │            │
│          │                  │   │              │            │
│          │                  │ Answer           │            │
│          └──────────────────┴──────────────────┘            │
│                          │                                  │
│                    Evaluation                               │
│          ┌───────────────────────────────┐                  │
│          │  Quantitative    │  LLM Judge │                  │
│          │  EM, F1, ROUGE   │  Groq 70B  │                  │
│          │  Retrieval Hit   │  200 sample│                  │
│          └───────────────────────────────┘                  │
│                          │                                  │
│              Charts + Markdown Report                       │
└─────────────────────────────────────────────────────────────┘
```

## SimpleRAG Flow
```
Question
   │
   ▼
Embed (all-MiniLM-L6-v2)
   │
   ▼
FAISS Search → Top-3 Passages
   │
   ▼
Build Prompt (system + context + question)
   │
   ▼
Groq API → llama-3.1-8b-instant
   │
   ▼
Answer
```

## AgenticRAG Flow
```
Question
   │
   ▼
Groq API (with tools: search, refine_search, finalize)
   │
   ├──► search(query) ──► FAISS ──► passages ──► back to LLM
   │
   ├──► refine_search(query) ──► FAISS ──► better passages ──► back to LLM
   │
   └──► finalize(answer) ──► EXIT LOOP
         (max 4 iterations)
```

## Tech Stack

| Component | Technology |
|---|---|
| LLM Inference | Groq API (free tier) |
| Generation Model | `llama-3.1-8b-instant` |
| Judge Model | `llama-3.3-70b-versatile` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Store | FAISS (IndexFlatIP) |
| Dataset | HuggingFace `datasets` (SQuAD v1.1) |
| Orchestration | Python (custom agentic loop) |
| Evaluation | Custom EM/F1 + Groq LLM Judge |
| Visualisation | Matplotlib + Seaborn |