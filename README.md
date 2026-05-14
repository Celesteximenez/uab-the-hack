# Clinical Trial Matchmaker

Agentic AI system for matching patient profiles to clinical trials.
Built for the Deloitte × UAB hackathon (May 2026) using LangGraph + Gemini.

Given a free-text patient history, the agent:

1. **Normalizes** the history into a structured Patient Profile (with conservative clinical inferences).
2. **Plans** multiple complementary ClinicalTrials.gov queries.
3. **Retrieves** candidate trials using both `query.cond` (strict) and `query.term` (full-text) passes.
4. **Pre-filters** by patient demographics and a semantic-aware lexical pre-ranker.
5. **Evaluates** each trial criterion-by-criterion (`met` / `not_met` / `not_enough_info`).
6. **Scores** trials with a deterministic formula and **re-ranks** the top candidates with an LLM cross-encoder.
7. **Generates pre-screening dossiers** with criteria tables, attention flags, and clinical questions for missing information.

## Tasks covered (per Deloitte × UAB brief)

| Brief task | Implementation |
|---|---|
| 1. Strategic retrieval | Multi-query planner + `query.cond` + `query.term` dual-pass, demographic prefilter, semantic-aware pre-ranker |
| 2. Eligibility verification | Per-criterion structured evaluator (met / not_met / NEI), with rules for negations, temporal logic, and biomedical inference |
| 3. Reasoned ranking | Deterministic scoring formula (criteria, blockers, NEI, phase, recruitment) + LLM cross-encoder re-rank |
| 4. Missing information | Questioner agent that polishes critical-NEI gaps into clinician-grade questions |
| 5. Pre-selection dossier | Structured per-trial dossier with summary, criteria table, attention flags, blockers, and questions |
| 6. Continuous monitoring (optional) | Not implemented |

## Architecture

```
        free-text patient history
                  │
                  ▼
  ┌────────────────────────────────────────┐
  │  1. normalize_patient    (Gemini call) │  → structured PatientProfile
  ├────────────────────────────────────────┤
  │  2. plan_queries         (Gemini call) │  → 3 search queries
  ├────────────────────────────────────────┤
  │  3. retrieve_trials  (CT.gov, 2 passes)│  → ~150-220 candidates
  ├────────────────────────────────────────┤
  │  4. prefilter + pre-rank  (no LLM)     │  → top-25 candidates
  ├────────────────────────────────────────┤
  │  5. evaluate_trials      (Gemini ×25)  │  → per-criterion evaluations
  ├────────────────────────────────────────┤
  │  6. score + LLM rerank   (Gemini ×1)   │  → final ranked list
  ├────────────────────────────────────────┤
  │  7. refine_questions + dossier         │  → top-K dossiers
  └────────────────────────────────────────┘
                  │
                  ▼
            ranked trials + dossiers
```

## Repository layout

```
.
├── README.md                ← this file
├── backend/
│   ├── app.py               ← Streamlit frontend (main demo UI)
│   ├── requirements.txt     ← pinned Python deps
│   ├── data/                ← TREC 2021 + 2022 topics + qrels
│   ├── src/
│   │   ├── graph.py         ← LangGraph orchestrator (7 nodes)
│   │   ├── schemas.py       ← Pydantic models
│   │   ├── scoring.py       ← Deterministic scoring formula
│   │   ├── ranker.py        ← Lexical pre-ranker
│   │   ├── llm.py           ← Shared Gemini client + retry
│   │   ├── cache.py         ← Disk cache for LLM evaluations
│   │   ├── embeddings.py    ← (disabled by default — ablation only)
│   │   ├── data_loader.py   ← TREC topics loader
│   │   ├── main.py          ← FastAPI app (alternative API entry)
│   │   ├── tools/
│   │   │   └── ct_api.py    ← ClinicalTrials.gov v2 client
│   │   └── agents/
│   │       ├── patient_normalizer.py
│   │       ├── query_planner.py
│   │       ├── evaluator.py
│   │       ├── reranker.py    ← LLM cross-encoder rerank
│   │       ├── questioner.py
│   │       └── dossier.py
│   ├── scripts/
│   │   ├── eval_trec.py     ← TREC benchmark CLI (Recall@20 / NDCG@10)
│   │   └── error_analysis.py← What kinds of relevant trials we miss
│   └── cache/evals/         ← Per-criterion eval cache (~600KB)
└── src_baseline/            ← Frozen v0.1 baseline kept for A/B comparison
```

## Setup

### 1. Clone and create virtual environment

```bash
git clone <repo-url> clinical-trial-matchmaker
cd clinical-trial-matchmaker/backend
python3.12 -m venv env
source env/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### 2. Configure Gemini API key

Create `backend/.env`:

```bash
GEMINI_API_KEY=your-google-ai-studio-api-key-here
```

Get a free key at https://aistudio.google.com/apikey.

### 3. Run the Streamlit frontend (main demo)

```bash
cd backend
streamlit run app.py
```

Opens at http://localhost:8501. Pick a TREC patient from the sidebar (or paste a free-text history), click **▶ Run agent**, and inspect the dossiers.

### 4. Run the FastAPI backend (optional)

```bash
cd backend
uvicorn src.main:app --reload --port 8000
# docs at http://localhost:8000/docs
```

Endpoints:
- `GET /api/patients` — list TREC patient IDs
- `GET /api/match/{patient_id}` — run pipeline on a TREC topic
- `POST /api/match` — run pipeline on free-text history
- `POST /api/eval/trec` — generate predictions.json for evaluation

### 5. TREC autoevaluation (Recall@20 + NDCG@10)

```bash
cd backend
CT_API_INCLUDE_ALL_STATUSES=1 python -m scripts.eval_trec \
    --year 2021 \
    --qrels data/qrels2021.txt \
    --limit 5 \
    --top-k 20 \
    --out predictions_5p.json
```

Flags:
- `CT_API_INCLUDE_ALL_STATUSES=1` — disables the `RECRUITING`-only retrieval filter so the pool matches the TREC qrels universe (which includes completed trials judged in 2021).
- `--limit N` — restrict to first N patients.
- `--qrels <file>` — if present, computes Recall@20 and NDCG@10 against qrels.

### 6. Error analysis (which relevant trials we miss)

```bash
python -m scripts.error_analysis --pred predictions_5p.json --qrels data/qrels2021.txt --top-k 20
```

## Configuration

All knobs read from environment variables. Defaults are sensible.

| Var | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | — | Google AI Studio API key (required) |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Chat/eval model name |
| `GEMINI_EMBED_MODEL` | `models/gemini-embedding-001` | Embedding model (only used if explicitly enabled) |
| `GEMINI_TEMPERATURE` | `0.1` | Sampling temperature |
| `CT_API_INCLUDE_ALL_STATUSES` | `0` | Set to `1` for TREC eval (no recruitment status filter; flattens phase/recruiting bonuses in scoring) |
| `RANKER_USE_EMBEDDINGS` | `0` | Set to `1` to enable hybrid lexical+semantic pre-ranking (disabled by default — empirically hurts NDCG@10 with generic Gemini embeddings) |

## Results — TREC Clinical Trials 2021 (5 patients sample)

| Metric | Score | Reference (literature) |
|---|---|---|
| **Recall@20** | **0.056** | BM25 baseline ≈ 0.10–0.15 |
| **NDCG@10** | **0.375** | BERT reranker baseline ≈ 0.30–0.40 |

The system reaches **BERT-reranker-level** NDCG@10 on a small sample with a free-tier LLM and no fine-tuning. Recall@20 is below baseline due to TREC's wide relevant-set per patient (often 150-300 relevants → mathematical ceiling of `20 / N_relevant`).

See `MEMORIA.md` (or the technical memo) for full ablation tables, error analysis, and discussion.

## Model and configuration

- **LLM**: `gemini-3.1-flash-lite` (Google AI Studio free tier — 15 RPM / 500 RPD)
- **Embeddings (optional, off by default)**: `gemini-embedding-001`
- **Temperature**: 0.1
- **Max output tokens**: 4096
- **Pre-ranker**: lexical semantic-aware (BM25-style with term-bucket weighting + brief_summary)
- **Re-ranker**: 1-call LLM cross-encoder over the top-15
- **Cache**: content-addressed disk cache (`backend/cache/evals/`) keyed by patient summary + trial id + criteria text + prompt version. Lets the scoring formula iterate without re-running the LLM.

## Known limitations

- Free-tier LLM: a better model (Gemini 2.5 Pro / Claude / GPT-4o) would likely yield +20–30% NDCG.
- No fine-tuning on TREC qrels: zero-shot system; trained cross-encoders would set a higher ceiling.
- Generic embeddings: Gemini embeddings are web-trained, not biomedical. PubMedBERT or SapBERT would likely improve dense retrieval.
- TREC qrels do not include per-criterion ground truth; Micro-F1 is reported using the closest available proxy (trial-level eligibility).

## Reproducing the headline numbers

```bash
# (requires GEMINI_API_KEY in backend/.env)
cd backend
CT_API_INCLUDE_ALL_STATUSES=1 python -m scripts.eval_trec \
    --year 2021 --qrels data/qrels2021.txt --limit 5 \
    --top-k 20 --out predictions_5p_repro.json
```

Expected: `Recall@20 ≈ 0.056`, `NDCG@10 ≈ 0.375`. (Tolerance of ±5% due to LLM stochasticity at temperature 0.1.)

## License

Built for an academic hackathon. Released as-is for evaluation purposes.
