# FinSight AI

**Financial statement search and question answering with page-level citations**

FinSight AI lets a reader compare Apple, Microsoft and Tesla across FY2022–FY2024, ask questions about reported figures and open the source PDF at the cited page. A FastAPI dashboard combines a local financial index with OpenAI answer generation.

[Quick start](#quick-start) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Limitations](#limitations) · [Attribution](#attribution)

## Why financial context matters

A search for Tesla’s FY2024 gross profit retrieved **17,450**, **14,810** and **2,640**, all in USD millions. The consolidated statement on PDF page 10 reports 17,450. Other rows on page 38 contain the two smaller figures. Matching a company, year and metric alone leaves the accounting scope ambiguous.

FinSight flags competing amounts before generation. In the recorded test, the chatbot withheld this answer and used zero generation tokens. The trade-off is measurable. Across 18 answerable benchmark questions, the chatbot answered 12 and withheld six.

## Try these questions

| Question | Observed behavior |
|---|---|
| What was Apple's revenue in 2024? | USD 391,035 million, with a link to Apple PDF page 16 |
| Compare Apple and Microsoft revenue in 2024. | USD 391,035 million and USD 245,122 million, with both sources |
| What was Tesla's gross profit in 2024? | `NUMERICAL_CONFLICT` |
| What was Google's revenue in 2024? | `UNSUPPORTED_OR_MISSING_COMPANY` |
| What was Apple's revenue in 2030? | `UNAVAILABLE_YEAR` |

The dashboard year selector changes the overview. Include the company and fiscal year in each chat question.

## Architecture

```mermaid
flowchart TD
    PDF["Annual report PDFs"] --> Pages["Extract text and retain PDF page numbers"]
    Pages --> Chunks["Build text chunks and financial rows"]
    Chunks --> Store["SQLite · content, metadata and vectors"]
    Q["Question"] --> Parse["Identify company, fiscal year and metric"]
    Parse --> Rows["Structured KPI lookup"]
    Parse --> Hybrid["FAISS and BM25 search"]
    Store --> Rows
    Store --> Hybrid
    Hybrid --> Rank["Reciprocal rank fusion and cross-encoder reranking"]
    Rows --> Check["Check scope and evidence"]
    Rank --> Check
    Check -->|Conflict or missing coverage| Stop["Explain why the answer was withheld"]
    Check -->|Evidence selected| LLM["Generate answer with OpenAI"]
    LLM --> Cite["Check citation identifiers"]
    Cite --> UI["FastAPI dashboard"]
    Stop --> UI
```

### How retrieval works

1. **Extract and normalize.** PyMuPDF reads each page. The chunker preserves company, report year, PDF page, units and available fiscal-year columns. For example, a 2024 report can support a 2022 question.
2. **Index locally.** Sentence Transformers generates 384-dimensional embeddings with `all-MiniLM-L6-v2`. SQLite persists vectors and metadata. FAISS provides vector search. Repeating ingestion on the same files skipped all 736 duplicate chunks in the recorded run.
3. **Select evidence.** Structured lookup targets financial rows. For text retrieval, BM25Plus matches keywords and FAISS finds semantically similar passages. Reciprocal rank fusion combines ranks across the two lists. The cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` scores query–passage pairs.
4. **Respond or abstain.** Guardrails check company and year coverage and flag conflicting financial values. The chatbot checks that citation numbers refer to supplied sources. The UI shows source links, latency and token counts.

The overview reads selected consolidated statement pages directly from SQLite. Chat considers a broader set of candidate rows. This explains why a figure can be available in a statement while a related chat question triggers review.

## Quick start

These commands target **Windows PowerShell, Python 3.12, Git and uv**. The application and evaluation packages use separate environments. Run all commands from the repository root after cloning.

### 1. Install the application

```powershell
git clone https://github.com/adityamaurya18/FinSight-AI.git
Set-Location .\FinSight-AI
uv venv .venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
uv pip check --python .\.venv\Scripts\python.exe
```

If you already have a local copy, skip cloning and open PowerShell in that folder. The standalone application uses SQLite and FAISS. It runs without PostgreSQL or Azure services.

### 2. Configure the API key

```powershell
if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
}
notepad .env
```

Set `OPENAI_API_KEY` locally and choose `OPENAI_MODEL`. The recorded runs used `gpt-4.1-mini`. Keep the real key out of Git. The first model load may download weights from Hugging Face. Chat sends questions and selected evidence to OpenAI. Evaluation also uses paid API requests.

### 3. Supply the reports

```powershell
New-Item -ItemType Directory -Force -Path .\data\raw_pdfs, .\data\faiss_store
```

Place the three PDFs in `data/raw_pdfs/`. The PDFs and generated index are excluded from Git. The table identifies the exact layout used in the recorded experiment.

| Filename | PDF pages | Income statement PDF page | Indexed chunks |
|---|---:|---:|---:|
| `2024_Apple.pdf` | 39 | 16 | 200 |
| `2024_Microsoft.pdf` | 61 | 24 | 284 |
| `2024_Tesla.pdf` | 54 | 10 | 252 |
| **Total** | **154** | | **736** |

**Check pagination before using different PDF editions.** The dashboard uses the `PAGES` mapping in `finsight_app.py`. Count PDF pages from 1, including blank pages. Printed report page numbers can differ. For other editions, review the mapping and benchmark reference pages before interpreting results. The exact source PDFs are required to reproduce the original chunk counts.

### 4. Build the index and start the server

```powershell
.\.venv\Scripts\python.exe -m ingestion.local_ingestion
.\.venv\Scripts\python.exe -m uvicorn finsight_app:app --host 127.0.0.1 --port 8000
```

Open the [dashboard](http://127.0.0.1:8000) or [API documentation](http://127.0.0.1:8000/docs). Keep the terminal open. Press **Ctrl+C** to stop the server.

To check the local data without generating an answer, run this in a second PowerShell terminal.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/metrics | ConvertTo-Json -Depth 6
```

If the overview displays dashes, check the report filenames, PDF page mapping and extracted units. The saved retrieval score appears only when the holdout results CSV is available.

## Evaluation

### Recorded results

The corpus contained **152 text-bearing pages**, **690 text chunks** and **46 structured financial rows**. Two pages had no extractable text. The evaluation sets contain 18 development questions and 18 additional questions over the same three companies.

| Measure | Recorded result | Scope |
|---|---:|---|
| Retrieval Hit@1 | 17/18 (94.44%) | Earlier holdout retrieval run |
| Retrieval MRR@5 | 0.9444 | Same 18 retrieval queries |
| Answer coverage | 12/18 (66.67%) | Chatbot run with guardrails |
| Numerical conflicts | 6/18 (33.33%) | Two Apple and four Tesla questions |
| Numerical agreement | 12/12 | Manual amount comparison on answered questions |
| RAGAS faithfulness | 0.9583 | 12 generated answers |
| RAGAS answer relevancy | 0.9281 | 12 generated answers |
| RAGAS context precision | 1.0000 | One selected evidence block per answer |
| RAGAS context recall | 1.0000 | One selected evidence block per answer |
| DeepEval G-Eval correctness | 0.8658 | 12 generated answers |

**How to interpret the scores.** Retrieval and generation were measured in separate runs. The six withheld answers count against coverage and were excluded from the five judge metrics. All 18 questions have reference answers. Each scored response had a single selected evidence block, so perfect context precision says little about ranking several candidates. G-Eval is a mean judge score, not a percentage of correct answers.

One useful failure case was H010. The chatbot gave the expected Microsoft gross profit of USD 146,052 million and added an explanation. G-Eval scored it 0.90 while faithfulness scored 0.50. The difference warrants checking which statements the retrieved evidence directly supports.

### Run the evaluation

After ingestion, use the application environment for retrieval and response generation.

```powershell
.\.venv\Scripts\python.exe -m evaluation.retrieval_metrics
.\.venv\Scripts\python.exe -m evaluation.holdout_evaluation
.\.venv\Scripts\python.exe -m evaluation.generate_responses
```

Install the separate scoring environment to isolate dependencies.

```powershell
uv venv .venv-eval --python 3.12
uv pip install --python .\.venv-eval\Scripts\python.exe -r requirements-eval.txt
uv pip check --python .\.venv-eval\Scripts\python.exe
.\.venv-eval\Scripts\python.exe -m evaluation.llm_evaluation
```

For a lower-cost scoring trial, set `TEST_LIMIT = 1` in `evaluation/llm_evaluation.py`. Use `None` to score all eligible answers. The limit affects scoring only. Generation and scoring cache results by question ID. Archive previous outputs before changing questions, evidence, prompts or models so old scores are not reused.

| Output | Contents |
|---|---|
| `evaluation/holdout_results/holdout_results.csv` | Per-question retrieval results |
| `evaluation/llm_results/generated_responses.json` | Answers, evidence, statuses and usage |
| `evaluation/llm_results/evaluation_scores.json` | Per-answer scores and judge reasoning |
| `evaluation/llm_results/evaluation_summary.json` | Mean scores and sample counts |

## Project structure

| Path | Responsibility |
|---|---|
| `finsight_app.py` | FastAPI dashboard, metrics, chat and PDF routes |
| `ingestion/` | Page extraction, financial chunking and local indexing |
| `embeddings/` | Sentence Transformer embedding interface |
| `vectorstore/` | FAISS search and SQLite persistence |
| `rag/` | Query parsing, structured retrieval, BM25, fusion and reranking |
| `validation/` | Evidence checks and conflict handling |
| `llm/` | Prompt construction, generation and citation checks |
| `evaluation/` | Benchmark questions, experiments, metrics and response scoring |

## Limitations

- **Accounting scope.** Consolidated and segment figures can share a label. A useful next improvement is to retain statement type and segment headers during extraction.
- **Citation support.** A valid citation identifier does not prove every claim is supported. Open the linked page to check the figure and units.
- **Generalization.** The benchmark is small and informed later changes. A fresh test on unseen companies and report layouts would provide stronger evidence.
- **Local deployment.** The example binds to localhost. Public hosting would require access controls, API spending limits and a review of report distribution rights.

## Attribution

FinSight AI was developed by [Aditya Maurya](https://github.com/adityamaurya18) with AI coding assistance. The project draws on [Sandesh Hase’s AI-Powered Investor Intelligence Platform](https://github.com/Sandesh-hase/AI-Powered-Investor-Intelligence-Platform) as its starting point.

The work presented here focuses on local PDF ingestion, fiscal-year-aware financial rows, hybrid retrieval, numerical conflict checks, a standalone FastAPI dashboard and reproducible evaluation scripts. The reported measurements come from local experiments on Apple, Microsoft and Tesla FY2024 report files.
