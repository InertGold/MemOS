# MemOS

**An OS-Inspired, Version-Controlled Context Memory System for Long-Running AI Agents**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.0-009688?logo=fastapi&logoColor=white)](backend/main.py)
[![React 19](https://img.shields.io/badge/React-19.0-61DAFB?logo=react&logoColor=black)](frontend/package.json)
[![Vite 6](https://img.shields.io/badge/Vite-6.2-646CFF?logo=vite&logoColor=white)](frontend/vite.config.js)
[![Tailwind CSS v4](https://img.shields.io/badge/Tailwind_CSS-v4.1-06B6D4?logo=tailwindcss&logoColor=white)](frontend/package.json)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-FF6F00)](backend/storage/vector_store.py)

> A specialized context engine and observability dashboard for building resilient, infinite-memory AI agents.

![MemOS Telemetry Dashboard](docs/dashboard.png)

---

## 1. Executive Summary

**MemOS** is a high-performance context engine that reimagines an LLM's finite context window as **operating-system-managed virtual memory**.

Long-running AI agents—such as coding assistants, research companions, and multi-session planners—suffer from three structural failure modes under conventional context strategies:

| Strategy | Core Limitation |
|---|---|
| **Full-History Replay** | Token cost and inference latency scale linearly per turn until the prompt overflows the context window. |
| **Fixed Sliding Window** | Discards early architectural decisions and user constraints, causing catastrophic forgetting. |
| **Basic RAG** | Retrieves chunks on demand but lacks lifecycle policies, budget guarantees, plain-language explainability, or state rollback. |

### Ideal Use Cases

- **Autonomous Coding Agents:** Maintain deep architectural context across days of iterative software development without token overflow.
- **Research Companions:** Ingest massive document libraries and continuously chat with the data without losing the initial constraints.
- **Infinite Roleplay & Gaming:** Keep NPCs logically consistent over thousands of turns by paging out old lore and paging it back in when semantically triggered.

MemOS solves these problems by inserting a model-independent **memory management kernel** between the user and the LLM:

- **Semantic LRU Paging & Tiered Memory:** Every `User + Assistant` turn pair is content-addressed (`SHA-256`) and managed across **HOT** (verbatim active context), **WARM** (single-pass compressed summaries), and **COLD** (paged-out vector archive in ChromaDB), plus an isolated **ARCHIVE** state for manual eviction and branch/rollback isolation.
- **Strict 2,048-Token Budget Enforcement:** Every turn passes through a two-stage eviction/compression engine (`run_eviction_pass`) and an iterative BPE token-count safeguard (`build_context`) that strictly guarantees `prompt_tokens <= 2048`.
- **Semantic Page Faults:** When user input semantically aligns with previously evicted context (`score > 0.40`), MemOS triggers an automatic **Semantic Page Fault** (`PAGE_IN`), hydrating the verbatim memory from disk back into the **HOT** tier.
- **Git-Style Conversation Versioning:** Every turn commits an immutable SHA-256 snapshot (`v-<16-hex>`) recording active/warm memory manifests, parent pointers, topic labels, and plain-English decision logs—enabling **lossless time-travel rollback** and **isolated conversation branching**.

---

## 2. System Architecture & Data Pipeline

On every `POST /chat/message` request, [`process_turn`](backend/core/pipeline.py) executes an audited 8-step lifecycle pipeline: intake and embedding, Semantic Page Fault retrieval, adaptive eviction/compression under the **2,048-token** ceiling, BPE-verified context assembly, LLM generation, persistence across SQLite/ChromaDB/BlobStore, and a Git-style version commit.

```mermaid
flowchart TD
    U["User Input (POST /chat/message)"] --> IN["Step 2: Intake & Embedding (Token Count + Query Vector)"]

    subgraph SPF["Semantic Page Fault Handler (backend/core/retriever.py)"]
        IN --> VS["Query ChromaDB Top-K = 5 Cosine Search (Excluding Active & ARCHIVE)"]
        VS --> CHK{"Composite Score > 0.40?"}
        CHK -->|"No (Score <= 0.40)"| STAY_COLD["Remain in COLD Tier (No Page Fault)"]
        CHK -->|"Yes (Semantic Page Fault)"| PF["PAGE_IN: Pull Verbatim Blob from COLD to HOT"]
    end

    IN --> EE
    PF --> EE

    subgraph EV["Eviction Engine & Budget Enforcement (backend/core/eviction_engine.py)"]
        EE["Eviction Engine (run_eviction_pass): Score Unpinned Active Memories"] --> BDG{"Active + Incoming <= 2,048 Tokens?"}
        BDG -->|"Yes (Within Budget)"| ASM
        BDG -->|"No (Budget Overflow)"| PIN{"User Pinned?"}
        PIN -->|"Yes (Hard Skip)"| KEEP_HOT["Protect in HOT (Skip Eviction)"]
        PIN -->|"No (Lowest Score First)"| STG{"Score vs. Thresholds & Hysteresis (+/- 0.03)"}
        STG -->|"0.35 <= Score < 0.60 or Stage 2a Overflow"| COMP["Single-Pass Compress via Gemini 3.5 Flash-Lite (<= 30% Target)"]
        STG -->|"Score < 0.35 or Stage 2b Overflow"| EVICT["Page Out to COLD (Free Prompt Tokens)"]
        COMP --> WARM["WARM Tier (Compressed by Gemini 3.5 Flash-Lite)"]
        EVICT --> COLD["COLD Tier (Archived in ChromaDB + Raw Blob on Disk)"]
        WARM --> RECHECK["Recompute Token Sum & BPE Safeguard"]
        COLD --> RECHECK
        RECHECK --> BDG
    end

    subgraph ACT["Active Context & Generation"]
        HOT["HOT Tier (Active Context - Verbatim)"] --> ASM["Step 5: Context Builder (System + HOT + WARM + Paged-In + User)"]
        PF --> HOT
        KEEP_HOT --> HOT
        WARM --> ASM
        ASM --> LLM["Step 6: LLM Generation (Gemini 3.5 Flash-Lite / OpenAI-Compatible)"]
    end

    LLM --> SAVE["Persist Turn Pair as HOT (SQLite + BlobStore + ChromaDB)"]
    SAVE --> VER["Step 7: Git-Style Version Commit (SHA-256 Manifest + Decision Log)"]
    VER --> RESP["Step 8: Return Reply + Telemetry (Token Stats, Page Faults, Audit Log)"]
```

### Memory Tier Lifecycle

| Tier | Context Residency | Storage Representation | Lifecycle Behavior |
|---|---|---|---|
| **HOT** | Included verbatim | `raw_text` in `storage/blobs/{memory_id}.json` + metadata in SQLite | Holds recent, pinned, or newly paged-in memories (`score >= 0.60`). |
| **WARM** | Included compressed | Single-pass `summary` (`<= 30%` tokens) in blob + SQLite; `raw_text` preserved | Compressed once by `gemini-3.5-flash-lite` (never re-summarized to prevent cascading loss). |
| **COLD** | Excluded from prompt | Vector indexed in ChromaDB (`memory_embeddings`) + verbatim JSON blob | Zero prompt token cost; automatically promoted back to **HOT** on a Semantic Page Fault (`score > 0.40`). |
| **ARCHIVE** | Excluded from prompt & search | Marked `ARCHIVE` in SQLite + ChromaDB metadata | Created via manual Force Evict or timeline isolation on rollback/branching; manually restorable. |

### Repository Structure

```text
MemOSExact/
├── backend/
│   ├── api/                    # FastAPI routers (chat, memory, versions, settings, deps)
│   ├── core/                   # pipeline, eviction_engine, memory_scorer, retriever,
│   │                           # compressor, context_builder, version_manager, decision_logger
│   ├── models/                 # SQLAlchemy ORM models (orm.py) & Pydantic schemas (schemas.py)
│   ├── providers/              # ModelProvider ABC, GeminiProvider, OpenAIProvider, ProviderRegistry
│   ├── storage/                # SQLite session/engine (db.py), ChromaDB (vector_store.py), BlobStore
│   ├── config.py               # Centralized Settings & hyperparameters
│   └── main.py                 # FastAPI app entrypoint & lifespan setup
├── frontend/
│   ├── src/
│   │   ├── api/client.js       # Axios client for MemOS backend endpoints
│   │   ├── components/         # ChatWindow, MemoryPanel, VersionHistory, ProviderBar, tierStyles
│   │   ├── App.jsx             # Split-pane telemetry dashboard
│   │   └── index.css           # Tailwind CSS v4 theme & dark zinc tokens
│   ├── DESIGN.md               # Telemetry Console UI specification
│   ├── package.json
│   └── vite.config.js          # Vite dev proxy -> localhost:8000
├── storage/                    # Runtime SQLite DB, ChromaDB persistence, JSON blobs, provider presets
├── tests/                      # Offline unit & integration test suite (MockModelProvider)
├── test_phase0.py              # Phase 0 foundation smoke test
├── test_phase1.py              # Phase 1 30-turn paging & eviction simulation
├── test_phase2.py              # Phase 2 Git-style branching & lossless rollback test
├── test_phase3.py              # Phase 3 FastAPI TestClient end-to-end workflow
└── requirements.txt
```

### Core REST Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | `GET` | Backend readiness check (`{"status": "ok", "phase": "3"}`) |
| `/chat/message` | `POST` | Execute Steps 1–8 pipeline; returns reply, `token_stats`, `page_faults`, `decision_log`, and `version_id` |
| `/memory/state` | `GET` | Inspect all memories with tier, composite score, breakdown, pin flag, and tier counts |
| `/memory/{memory_id}/pin` | `POST` | Pin a memory to protect it from compression and eviction |
| `/memory/{memory_id}/unpin` | `POST` | Remove pin protection so the memory participates normally in eviction |
| `/memory/{memory_id}/evict` | `POST` | Manually force-evict a memory to `ARCHIVE` |
| `/memory/{memory_id}/restore` | `POST` | Manually restore a `COLD` or `ARCHIVE` memory back to `HOT` |
| `/memory/{memory_id}/expand` | `GET` | Retrieve original verbatim `raw_text` and cached `summary` from `BlobStore` |
| `/versions` | `GET` | Fetch commit timeline (`branch_id`, `include_ancestors`) and branch heads |
| `/versions/{version_id}` | `GET` | Inspect a single version manifest |
| `/versions/{version_id}/rollback` | `POST` | Losslessly restore SQLite and ChromaDB state to `version_id` |
| `/versions/{version_id}/branch` | `POST` | Fork a new isolated branch from `version_id` and switch to it |
| `/settings/providers` | `GET`, `POST` | View or update Gemini/OpenAI-compatible provider configs and active target |
| `/settings/providers/test` | `POST` | Verify API key validity and latency for the selected provider |

---

## 3. Hyperparameters & Tuning

Every memory decision in MemOS is deterministic, inspectable, and mathematically grounded in [`backend/config.py`](backend/config.py), [`backend/core/memory_scorer.py`](backend/core/memory_scorer.py), and [`backend/core/eviction_engine.py`](backend/core/eviction_engine.py).

### Composite Scoring Formula

On each turn, candidate and active memories are evaluated with a four-factor weighted score normalized to `[0.0, 1.0]`:

$$\text{Score}(m, q) = w_1 \cdot \text{Recency}(m) + w_2 \cdot \text{Frequency}(m) + w_3 \cdot \text{Relevance}(m, q) + w_4 \cdot \text{PinBonus}(m)$$

Where each component is computed in [`score_memory`](backend/core/memory_scorer.py):

- **Recency:** $\text{Recency}(m) = \frac{1}{1 + \max(0, t_{current} - t_{lastAccess})}$ — smooth hyperbolic decay across conversation turns.
- **Frequency:** $\text{Frequency}(m) = \min(\frac{accessCount}{MAXFREQ}, 1.0)$ — saturating access counter capped at `MAX_FREQ = 8`.
- **Semantic Relevance:** $\text{Relevance}(m, q) = \text{clamp}(\cos(e_m, e_q), 0.0, 1.0)$ — cosine similarity between the memory and query embeddings.
- **Pin Bonus:** $\text{PinBonus}(m) = 1.0$ if user-pinned else $0.0$ — adds `w4` to live ranking and triggers a **hard eviction/compression bypass** inside `run_eviction_pass` (raising `PinnedBudgetExceededError` / HTTP `409` only if pinned memories alone exceed the token budget).

### Tuned Default Constants

All defaults live in the Pydantic `Settings` class (`backend/config.py`) and can be overridden via environment variables:

| Parameter | Config Symbol | Default | Engineering Role & Rationale |
|---|---|---|---|
| **Token Budget** | `TOKEN_BUDGET` (`token_budget`) | `2048` | Strict upper bound enforced across active prompt assembly, eviction passes, and BPE formatting reserves. |
| **Semantic Retrieval Threshold** | `RETRIEVAL_THRESHOLD` (`retrieval_threshold`) | `0.40` | Minimum composite score (`score > 0.40`) required for a **COLD** candidate to trigger a **Semantic Page Fault** (`PAGE_IN`) back to **HOT**, preventing spurious topic-drift page-ins. |
| **Retrieval Top-K** | `TOP_K` (`retrieval_top_k`) | `5` | Maximum candidate vectors fetched from ChromaDB per turn (excluding active and `ARCHIVE` memories). |
| **Recency Weight** | `W1_RECENCY` (`w1_recency`) | `0.20` | Preserves short-term conversational momentum without starving older foundational facts. |
| **Frequency Weight** | `W2_FREQUENCY` (`w2_frequency`) | `0.15` | Rewards memories repeatedly pulled into active reasoning across turns. |
| **Relevance Weight** | `W3_RELEVANCE` (`w3_relevance`) | `0.55` | Dominant weight (`55%`) ensuring semantically pertinent context is retained or paged in first, even after long topic shifts. |
| **Pin Weight** | `W4_PIN` (`w4_pin`) | `0.10` | Boosts pinned priority in live UI sorting alongside hard eviction protection. |
| **Frequency Saturation Cap** | `MAX_FREQ` (`max_freq`) | `8` | Prevents a single early turn from dominating scoring indefinitely. |
| **HOT Tier Threshold** | `HOT_THRESHOLD` (`hot_threshold`) | `0.60` | Unpinned **HOT** memories scoring below `0.60` (outside hysteresis) become eligible for `HOT -> WARM` compression when over budget. |
| **WARM Tier Threshold** | `WARM_THRESHOLD` (`warm_threshold`) | `0.35` | Unpinned active memories scoring below `0.35` (outside hysteresis) are evicted directly to **COLD** when over budget. |
| **COLD Baseline Threshold** | `COLD_THRESHOLD` (`cold_threshold`) | `0.15` | Lower-bound archival threshold constant defined in `Settings`. |
| **Hysteresis Band** | `HYSTERESIS_BAND` (`hysteresis_band`) | `0.03` | Anti-thrashing deadband (`|score - threshold| < 0.03`) around `0.60` and `0.35` in Stage 1 to prevent ping-ponging transitions; Stage 2a/2b deterministically overrides it if tokens must still be reclaimed to satisfy `2,048`. |
| **Compression Target Ratio** | `COMPRESSION_RATIO_TARGET` (`compression_ratio_target`) | `0.30` | Targets `<= 30%` of original token count during single-pass summarization (`target_tokens = max(1, int(raw_tokens * 0.30))`). |

---

## 4. Tech Stack

### Backend
- **FastAPI (`0.115.0`) & Uvicorn (`0.30.6`):** High-performance REST API (`backend/main.py`, `backend/api/`) with lifespan initialization, OpenAPI docs (`/docs`), and strict Pydantic v2 (`>=2.9.2`) schemas.
- **SQLite + SQLAlchemy (`2.0.35`):** Relational persistence (`storage/memos.db`) storing `memories`, `versions` (Git-style commit DAG), `branch_states`, and `decision_log` with `PRAGMA foreign_keys=ON`.
- **ChromaDB (`>=0.5.0`):** Embedded persistent vector database (`storage/chroma`) managing the `memory_embeddings` HNSW collection (`hnsw:space: cosine`).
- **Atomic JSON BlobStore:** Content-addressed local storage (`storage/blobs/{memory_id}.json`) preserving verbatim `raw_text`, cached single-pass `summary`, embedding model metadata, and timestamps.
- **Dynamic Provider Registry & Multi-Provider Layer:**
  - **Thread-Safe Runtime Registry (`ProviderRegistry`):** Allows dynamic API key updates, profile creation, connectivity tests, and zero-restart provider switching directly from the React UI (persisting non-secret model presets in `storage/provider_presets.json`).
  - **Google GenAI SDK (`google-genai`):** Default active provider (`gemini-3.5-flash-lite` for chat and single-pass memory compression; `gemini-embedding-001` for embeddings; native `count_tokens`).
  - **OpenAI SDK (`openai==1.51.0`):** Runtime-configurable OpenAI and OpenAI-compatible profiles (OpenAI, xAI Grok, Groq, or custom base URLs) with multi-key round-robin failover on `401`/`403`/`429` errors.
  - **tiktoken (`>=0.7.0`) & NumPy (`>=1.26.0`):** Deterministic BPE token accounting and vectorized cosine similarity scoring.
- **Pytest (`8.3.3`):** Fully offline unit and end-to-end test suite powered by `MockModelProvider`.

### Frontend (Telemetry Console)
- **React (`^19.0.0`):** Split-pane engineering console built with `ChatWindow`, `MemoryPanel`, `VersionHistory`, and `ProviderBar`.
- **Vite (`^6.2.0`):** Development server on port `5173` with reverse-proxy routing (`/chat`, `/memory`, `/versions`, `/settings`, `/health` -> `http://localhost:8000`).
- **Tailwind CSS (`^4.1.0` via `@tailwindcss/vite`):** High-density dark zinc observability UI (`frontend/DESIGN.md`) paired with `Inter` and `JetBrains Mono` (`tabular-nums`).
- **Axios (`^1.8.4`) & Lucide React (`^0.511.0`):** Structured REST client (`frontend/src/api/client.js`) and crisp stroke iconography.

---

## 5. Installation & Setup

### Prerequisites
- **Python 3.11+**
- **Node.js 18+** and **npm**
- An API key for **Google Gemini** or an **OpenAI-compatible** provider (configured directly inside the UI after booting)

### 1. Install Backend Dependencies

From the project root directory, create a virtual environment and install Python dependencies:

**macOS / Linux (Bash/Zsh):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Start the Backend Server (Uvicorn)

Run Uvicorn from the project root so the `backend` package resolves cleanly on port `8000`:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

- API base URL: `http://localhost:8000`
- Interactive Swagger docs: `http://localhost:8000/docs`

### 3. Install & Start the Frontend Server (Vite)

Open a **second terminal** in the `frontend/` directory:

```bash
cd frontend
npm install
npm run dev
```

- Telemetry Console URL: `http://localhost:5173`
- Vite automatically proxies `/chat`, `/memory`, `/versions`, `/settings`, and `/health` requests to `http://localhost:8000`.

### 4. API Key Configuration (UI-Driven)

MemOS does not require a `.env` file to start up. You can manage all LLM credentials directly through the React dashboard:

1. Boot the backend and frontend servers.
2. Open the UI at `http://localhost:5173`.
3. Click the **Providers** button in the top-right header.
4. Select your preferred provider (**Gemini**, **OpenAI**, **xAI Grok**, **Groq**, etc.), enter your API key, and hit **Save**.

*(Optional: For containerized deployments or power users, MemOS still supports a standard `.env` file in the root directory to securely inject `GEMINI_API_KEY` or `OPENAI_API_KEY` default values.)*

---

## 6. Testing & Verification

MemOS includes a fully offline test suite powered by `MockModelProvider` (`tests/conftest.py`), allowing developers to verify the entire memory lifecycle deterministically without external API keys or incurring API costs.

- **Phase 0 (`test_phase0.py`):** Foundation smoke test verifying basic backend connectivity and ORM health.
- **Phase 1 (`test_phase1.py`):** 30-turn simulation stressing Semantic LRU paging, eviction, and the 2,048-token budget.
- **Phase 2 (`test_phase2.py`):** Git-style branching and lossless rollback verification.
- **Phase 3 (`test_phase3.py`):** End-to-end workflow validation using the FastAPI `TestClient`.
- **Unit Tests (`tests/`):** Granular validation of compression, context building, eviction logic, semantic retrieval, and version management.

```bash
# Run the full offline test suite (unit tests + Phase 1–3 suites)
pytest

# Run an individual phase script directly
python test_phase1.py

# Run the standalone Phase 0 foundation smoke test
python test_phase0.py
```

---

## 7. License & Contributing

MemOS is released under the **MIT License**.

Contributions, pull requests, and architectural discussions—including eviction algorithm tweaks, alternative scoring weights, and new provider adapters—are highly encouraged. Feel free to open an issue or submit a PR to help push OS-inspired agent memory management forward.
