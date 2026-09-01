# AI Interview Coach

An adaptive, friction-based mock interview platform for **entry-level PM and AI PM candidates**, powered by **OpenAI** hosted models (`gpt-5-nano` on the fast tier) with an offline/local development path via **Ollama**.

Unlike standard AI chatbots that offer generic praise, AI Interview Coach introduces **deliberate friction** and **adaptive grounded generation**:
- **Dynamic Retrieval-Grounded Interviewer**: Generates context-aware, non-linear questions grounded in a 245-chunk interview corpus, maintaining a running mental model of candidate competency coverage (`InterviewPlanState`).
- **Critic & Quality Validator**: Pre-flight validation gate ensuring questions remain on-topic, non-repetitive, fresher-calibrated, and strictly protect hidden scenario data.
- **Product Sense Mode**: Challenges assumptions, injects real-world constraints, and forces explicit tradeoff prioritization.
- **Metrics Mode**: Multi-turn diagnostic root-cause investigation where the candidate uncovers clues through structured queries without leaking the hidden cause.
- **Batched Evaluator with Verified Evidence**: 2-call batched evaluation extracting claims backed by **fuzzy-verified quotes ($\ge 90\%$)** from the transcript, with explicit abstentions on low confidence.
- **Production Guardrails**: Session-level cost ceilings (`AIC_SESSION_COST_CAP_USD`), rolling summarization to bound context token growth, and resilient transaction rollback on transient API outages.

---

## 🏛️ System Architecture

```mermaid
graph TD
    subgraph Browser ["Frontend (React 18 + Vite + TypeScript)"]
        UI[Interview Loop / Review / Dashboard]
        API_Client[TanStack Query + API Client]
    end

    subgraph Backend ["Backend (FastAPI + Python 3.11)"]
        Router[FastAPI Routers & Middleware]
        Service[Service Layer: Framework-Free]
        
        subgraph AI_Core ["AI Orchestration Layer (LangGraph)"]
            Sanitize[Sanitizer: Untrusted Data Delimiters]
            PlanTracker[InterviewPlanState: Coverage Tracker]
            Retrieval[In-Process Vector Retrieval: 245 Chunks]
            Interviewer[Dynamic Interviewer + Critic Validator]
            Evaluator[Batched Evaluator: 2-Call Clean Scoring]
            Verifier[Verification: RapidFuzz Matcher >= 90]
        end
        
        DB[(SQLite / PostgreSQL via SQLAlchemy & Alembic)]
    end

    subgraph LLM_Providers ["LLM Providers"]
        OpenAI[OpenAI API: gpt-5-nano (Primary)]
        Ollama[Local Ollama: qwen2.5:3b (Offline / Dev Fallback)]
    end

    UI --> API_Client
    API_Client -->|HTTP / JSON| Router
    Router --> Service
    Service --> AI_Core
    Service --> DB
    AI_Core -->|LLMProvider Protocol| OpenAI
    AI_Core -.->|LLMProvider Protocol| Ollama
    Evaluator --> Verifier
```

---

## 🔑 Core Architectural Pillars

### 1. Enforced Interviewer / Evaluator Separation
The evaluator **never sees hidden state** — not the pushback ladder, not the scenario's hidden root cause, and not the interviewer's system prompt.
- **Interviewer Context**: Receives `InterviewState` (conversation history, candidate profile claims, active coverage plan).
- **Evaluator Context**: Receives `PublicTranscript` only (observable question-and-answer pairs).
- **Structural AST Test**: `tests/test_architecture.py` inspects the AST of `app/ai/evaluator.py` at test time to guarantee no imports or dependencies on hidden-state repositories exist.

```mermaid
sequenceDiagram
    participant Candidate
    participant Interviewer as Dynamic Interviewer (InterviewPlanState + Corpus)
    participant Critic as Critic Validator
    participant DB as Database
    participant Evaluator as Batched Evaluator (PublicTranscript only)
    
    Candidate->>Interviewer: Submit Answer
    Interviewer->>Critic: Proposed Question (Grounded in Corpus & History)
    Critic-->>Interviewer: Pass / Regenerate Verdict
    Interviewer->>DB: Persist SessionTurn & SessionState (Hidden Plan)
    Interviewer->>Candidate: Return Next Dynamic Question / Clue / Pushback
    Note over Candidate,Interviewer: Interview Concludes
    DB->>Evaluator: Construct PublicTranscript (Observable Turns Only)
    Evaluator->>Evaluator: 1. Batched Universal Scoring (0.1 Temp)
    Evaluator->>Evaluator: 2. Batched Role Scoring (0.1 Temp)
    Evaluator->>Evaluator: 3. Verify Extracted Quotes (RapidFuzz >= 90)
    Evaluator->>DB: Persist EvaluationResult & CompetencySnapshots
```

### 2. Adaptive Coverage Tracker & Dynamic Generation
- Tracks candidate competency dimensions via `InterviewPlanState` (`PROBED_STRONG`, `PROBED_WEAK`, `UNTESTED`, `SATISFIED`).
- Generates dynamic next turns tailored to candidate answers using in-process vector retrieval over 245 curated corpus chunks (question patterns, frameworks, moves, exemplars).
- Context lengths plateau gracefully under long sessions via rolling summarization (`summary_service.py`), bounding context while keeping full DB history intact.

### 3. Pre-Flight Critic Validation & Metrics Clue Protection
- Every proposed question passes through a strict Critic validator enforcing `on_topic`, non-repetition (cosine similarity < 0.82), entry-level fresher calibration, and fairness.
- In Metrics mode, the hidden root cause and locked clues remain pure deterministic data structures; the Critic blocks any question that leaks root-cause information before closing criteria are met.

### 4. Verified Evidence & Zero-Hallucination Target
- Every score claim is verified against candidate transcript text using substring and `rapidfuzz` partial matching ($\ge 90\%$).
- If extracted evidence fails verification, the quote is **dropped**, confidence is downgraded, and the dimension **abstains** rather than presenting fabricated evidence.

### 5. Production Guardrails & Cost Containment
- **Cost Ceiling**: Running per-session cost tracking (`total_cost_usd`) enforces `AIC_SESSION_COST_CAP_USD` ($0.50 default), concluding sessions gracefully with candidate notifications on cap reach.
- **Outage Resilience**: Transient API 503s or timeouts cleanly rollback transactions without session state corruption, allowing candidates to reload and resume seamlessly.
- **PII Redaction**: Application logging uses a custom `RedactPIIFilter` that redacts resumes, JDs, and candidate answers.

---

## 🚀 Quickstart

### Prerequisites

| Component | Requirement | Notes |
|---|---|---|
| **Python** | 3.11+ | [python.org](https://www.python.org/downloads/) |
| **Node.js** | 20+ LTS | [nodejs.org](https://nodejs.org/) |
| **OpenAI API Key** | Recommended | Get key at [platform.openai.com](https://platform.openai.com/) |
| **Ollama** | Optional (Offline Dev) | [ollama.com](https://ollama.com/download) |

### 1. Configure Environment
Copy `.env.example` to `backend/.env` and add your OpenAI API key:
```ini
OPENAI_API_KEY=your_openai_api_key_here
AIC_MODEL_PROFILE=openai-fast
```

*(For offline/local dev without OpenAI, set `AIC_MODEL_PROFILE=local` and run `ollama pull qwen2.5:3b-instruct-q4_K_M`)*

### 2. One-Command Setup
Run the automated setup script to configure virtualenv, install dependencies, run migrations, seed question/scenario/corpus banks:
```powershell
pwsh scripts\setup.ps1
```
*(Or via Windows PowerShell: `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1`)*

### 3. Run the Development Environment
Launch both backend and frontend in development mode:
```powershell
pwsh scripts\run-dev.ps1
```
- **Frontend**: http://localhost:5183
- **Backend API**: http://localhost:8020
- **Interactive OpenAPI Docs**: http://localhost:8020/docs

### 4. Re-Embed Corpus (One-Time After Adding a Real Key)
The 245 corpus chunks were originally embedded with a different provider's embedding model. After adding a real `OPENAI_API_KEY`, run this once to rebuild embeddings with `text-embedding-3-small` (effectively free — 245 short chunks at $0.02/1M tokens):
```powershell
make reembed-corpus
# Or: cd backend; .\.venv\Scripts\python scripts\rebuild_corpus_embeddings.py
```
You must also re-run this whenever you change the embedding model in `AIC_MODEL_PROFILE`.

---

## 🧪 Testing & Quality Assurance

### Automated Fast Test Suite (Zero Ollama Calls)
The full test suite uses `MockProvider` and runs in seconds without hitting the network or LLM:
```powershell
cd backend
.\.venv\Scripts\python -m pytest
```

### Type Checking & Linting
```powershell
cd backend
.\.venv\Scripts\ruff check .
.\.venv\Scripts\ruff format --check .
.\.venv\Scripts\mypy app/ai app/services app/graph
```

### Consistency & Guardrail Regression Harness (Live Model)
Runs the 25-case regression set 3 times against the live model to measure $\sigma$, band-hit rate ($\ge 80\%$), and evidence hallucination count ($= 0$):
```powershell
make eval-consistency
# Or: cd backend; .\.venv\Scripts\python scripts\eval_consistency.py
```

---

## 🔧 Troubleshooting

### 1. "Ollama isn't responding" / `LLMUnavailable`
- Verify the Ollama service is running: `curl http://localhost:11434/api/tags`
- Verify the model is pulled: `ollama list`
- Run the diagnostic script: `pwsh scripts\check-ollama.ps1`

### 2. Slow Inference Latency
- On a CPU-only machine (no GPU), 3B model turns typically take **8–20 seconds**. This is normal.
- The UI includes elapsed-time counters, progress indicators, and session resume capabilities so that browser reloads never lose in-flight turns.

### 3. Database Reset
To wipe and re-seed the local SQLite database:
```powershell
cd backend
Remove-Item aic.db -ErrorAction Ignore
.\.venv\Scripts\alembic upgrade head
.\.venv\Scripts\python -c "from app.db import SessionLocal; from app.services.question_service import load_seed_bank; from app.services.rubric_registry import registry; from app.services.scenario_service import load_scenarios; from pathlib import Path; db=SessionLocal(); load_seed_bank(db); load_scenarios(db); registry.load_all(Path('app/content/rubrics').resolve()); db.close()"
```

---

## 📁 Repository Layout

```
AI Interviewer/
├── AGENTS.md                 # Agent roles, invariants & working agreements
├── design.md                 # Technical design specification
├── implementation_plan.md    # Step-by-step master plan & acceptance criteria
├── task.md                   # Live project status & progress scoreboard
├── backend/
│   ├── app/
│   │   ├── ai/               # LLM provider, interviewer, evaluator, pushback, scenarios
│   │   │   └── prompts/      # Versioned prompt templates (.md)
│   │   ├── content/          # Curated seed questions, scenarios, and rubrics (YAML)
│   │   ├── graph/            # LangGraph interview-turn orchestration (nodes, build, state)
│   │   ├── models/           # SQLAlchemy 2.0 models (all user_id-scoped)
│   │   ├── routers/          # FastAPI HTTP endpoints
│   │   ├── schemas/          # Pydantic request/response & LLM output schemas
│   │   └── services/         # Framework-free business logic
│   ├── alembic/              # Database migrations
│   └── tests/                # Unit, contract, isolation, canary, and adversarial tests
├── frontend/
│   └── src/
│       ├── api/              # Typed backend client
│       ├── components/       # UI components (Transcript, Progress, Elapsed)
│       └── pages/            # App screens (Start, Profile, Interview, Done, History, Competency)
├── docs/                     # PRD, decision log, evaluation reports
└── scripts/                  # Automation scripts (setup.ps1, run-dev.ps1, check-ollama.ps1)
```
