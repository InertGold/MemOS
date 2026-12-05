# PROJECT BLUEPRINT — MemOS

---

## Refined Project Title

**MemOS: An OS-Inspired, Version-Controlled Context Memory System for Long-Running AI Agents**

*Subtitle: Treating an LLM's Context Window as Managed Memory — Semantic Paging, Adaptive Eviction, Compression, and Git-Style Versioned Recovery for Efficient, Transparent AI Agent Memory*

---

## Problem Statement & Objective

### Problem

Long-running AI agents (coding assistants, project planners, research tools) accumulate large conversation histories across many turns and sessions. Current approaches handle this poorly:

1. **Full-history approach:** Sending the entire conversation to the LLM every turn. This causes token counts and API costs to grow linearly, latency to increase, and eventually fails when the history exceeds the model's context window.

2. **Sliding-window approach:** Keeping only the most recent N messages. This is cheap but causes **catastrophic forgetting** — the agent loses critical early decisions, user preferences, and foundational context.

3. **Basic RAG approach:** Storing everything in a vector database and retrieving relevant chunks. This partially solves retrieval but provides **no lifecycle management** — no policy for what to keep verbatim vs. summarize vs. archive, no versioning of memory state, no transparency into what the system remembered or forgot, and no recovery mechanism when memory evolves incorrectly.

**None of these approaches treat context as a managed, finite resource with a lifecycle.** They either waste it, truncate it, or retrieve into it without strategy.

### Objective

Design and implement **MemOS** — a model-independent middleware layer that manages an AI agent's context the way an operating system manages RAM:

- **Measurable Goal 1:** Reduce per-turn token consumption by ≥40% compared to a full-history baseline on a 200+ message synthetic conversation, while maintaining ≥90% factual recall accuracy on planted facts.
- **Measurable Goal 2:** Provide a complete, inspectable version history of memory state that supports rollback and branching.
- **Measurable Goal 3:** Make every memory management decision (eviction, compression, retrieval) explainable to the user with a plain-language reason.

---

## System Architecture & Data Flow

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────┐
│                       USER                               │
│                    (Chat UI)                              │
└─────────────┬───────────────────────────────┬────────────┘
              │ User message                   │ Memory controls
              ▼                               ▼
┌─────────────────────────────────────────────────────────┐
│                    FastAPI Backend                        │
│  ┌───────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ Chat API  │  │ Memory API   │  │ Version API      │  │
│  └─────┬─────┘  └──────┬───────┘  └────────┬─────────┘  │
│        │               │                    │            │
│        ▼               ▼                    ▼            │
│  ┌──────────────────────────────────────────────────┐   │
│  │              MemOS CORE ENGINE                    │   │
│  │                                                   │   │
│  │  ┌──────────┐ ┌──────────┐ ┌────────────────┐   │   │
│  │  │ Context  │ │ Memory   │ │ Version        │   │   │
│  │  │ Builder  │ │ Scorer   │ │ Manager        │   │   │
│  │  └────┬─────┘ └────┬─────┘ └───────┬────────┘   │   │
│  │       │             │               │             │   │
│  │  ┌────▼─────┐ ┌─────▼────┐ ┌───────▼────────┐   │   │
│  │  │ Eviction │ │Retriever │ │ Branch/Rollback│   │   │
│  │  │ Engine   │ │(PageFault│ │ Controller     │   │   │
│  │  └────┬─────┘ │ Handler) │ └────────────────┘   │   │
│  │       │       └────┬─────┘                       │   │
│  │  ┌────▼─────┐ ┌────▼─────┐ ┌────────────────┐   │   │
│  │  │Compressor│ │Embedding │ │ Decision       │   │   │
│  │  │          │ │ Search   │ │ Logger         │   │   │
│  │  └──────────┘ └──────────┘ └────────────────┘   │   │
│  └──────────────────────────────────────────────────┘   │
│                         │                                │
│           ┌─────────────┼────────────────┐              │
│           ▼             ▼                ▼              │
│     ┌──────────┐  ┌──────────┐  ┌──────────────┐      │
│     │ SQLite   │  │ ChromaDB │  │ File Storage │      │
│     │ metadata │  │ vectors  │  │ raw blobs    │      │
│     │ versions │  │ embeddings│  │ originals    │      │
│     └──────────┘  └──────────┘  └──────────────┘      │
│                         │                                │
│                         ▼                                │
│              ┌────────────────────┐                     │
│              │ Model Provider     │                     │
│              │ (Abstraction Layer)│                     │
│              │                    │                     │
│              │  OpenAI | Gemini   │                     │
│              │  Claude | Local    │                     │
│              └────────────────────┘                     │
└─────────────────────────────────────────────────────────┘
```

### End-to-End Data Flow — What Happens on Every User Message

```
STEP 1: USER SENDS MESSAGE
│
▼
STEP 2: MESSAGE INTAKE
│  - Assign a unique memory_id (content-addressed hash)
│  - Compute embedding via embedding model
│  - Store: raw text → File Storage, embedding → ChromaDB, metadata → SQLite
│  - Token count the message
│
▼
STEP 3: RETRIEVAL PASS ("Semantic Page Fault Handler")
│  - Embed the user query
│  - Search ChromaDB for top-K similar memories NOT currently in active context
│  - Score each retrieved memory using the Memory Scoring Formula
│  - If any retrieved memory scores above the RETRIEVAL_THRESHOLD:
│      → Flag a "Semantic Page Fault"
│      → Mark these memories as candidates for page-in
│  - Log the page fault event with reason
│
▼
STEP 4: EVICTION & COMPRESSION PASS
│  - Score ALL currently active (HOT) memories using the Memory Scoring Formula
│  - If active context + new memories would exceed TOKEN_BUDGET:
│      → Sort active memories by score (ascending)
│      → For lowest-scoring memories:
│          - If score < EVICT_THRESHOLD → move to COLD (page-out)
│          - If score < COMPRESS_THRESHOLD → compress to WARM (summarize via LLM)
│          - If user-pinned → skip
│      → Continue until active context fits within TOKEN_BUDGET
│  - Log every eviction/compression with reason and score breakdown
│
▼
STEP 5: CONTEXT ASSEMBLY
│  - Build the final prompt:
│      [System prompt]
│      [HOT memories — verbatim, ordered by relevance]
│      [WARM memories — summaries, ordered by relevance]
│      [Newly paged-in memories from Step 3]
│      [Current user message]
│  - Verify total token count ≤ TOKEN_BUDGET
│
▼
STEP 6: LLM CALL
│  - Send assembled context to Model Provider
│  - Receive response
│  - Token-count the response
│
▼
STEP 7: VERSION COMMIT
│  - Snapshot the current memory state (which memories are HOT/WARM/COLD/ARCHIVE)
│  - Create a new version commit:
│      {version_id, parent_version, timestamp, topic_label, active_memory_ids,
│       warm_memory_ids, decision_log_entries}
│  - Store in SQLite version table
│
▼
STEP 8: RESPONSE DELIVERY
│  - Return LLM response to the user
│  - Attach: page fault log, eviction log, token stats, current memory state
│  - UI renders the response + transparency panel
```

---

## Methodology

### Core Algorithm: Adaptive Memory Scoring

Every memory unit is scored on each turn using a **weighted composite score**. This score determines the memory's tier (HOT/WARM/COLD/ARCHIVE) and whether it gets evicted, compressed, or retained.

#### Scoring Formula (MVP)

```
Score(memory, query) = w₁ · Recency(memory)
                     + w₂ · Frequency(memory)
                     + w₃ · SemanticRelevance(memory, query)
                     + w₄ · PinBonus(memory)
```

Where:
- **Recency(m)** = `1 / (1 + turn_number - last_access_turn)` — decays as the memory ages since last use
- **Frequency(m)** = `min(access_count / MAX_FREQ, 1.0)` — normalized access frequency
- **SemanticRelevance(m, q)** = `cosine_similarity(embedding(m), embedding(q))` — how relevant is this memory to the current query
- **PinBonus(m)** = `1.0 if user-pinned else 0.0` — user override to protect important memories

**Default weights (tunable):** `w₁=0.20, w₂=0.15, w₃=0.55, w₄=0.10`

Semantic relevance is deliberately weighted highest because the most critical failure mode is evicting something the user is about to ask about.

#### Tier Thresholds

```
Score ≥ 0.60  →  HOT    (keep verbatim in active context)
Score ≥ 0.35  →  WARM   (compress to summary, keep in context)
Score ≥ 0.15  →  COLD   (page out, available for retrieval)
Score < 0.15  →  ARCHIVE (deep storage, recoverable but not searched by default)
```

Thresholds are configurable and will be tuned experimentally.

### Compression Method

- **Single-pass LLM summarization** only. Input: verbatim memory text. Output: structured summary (≤30% of original token count).
- Original text is **always preserved** in file storage for recovery.
- Summaries are never re-summarized (no cascading compression) to prevent information degradation.

### Retrieval Method (Semantic Page Fault)

- **Embedding search** via ChromaDB using the current user query as the search vector.
- Top-K results (K=5 default) are scored and filtered.
- Memories scoring above `RETRIEVAL_THRESHOLD = 0.50` are paged into the active context.
- Every page-in is logged as a "Page Fault" event with: memory_id, relevance score, what was evicted to make room, and the reason.

### Versioning Method (Git-Style Commits)

Each version commit stores:
```json
{
  "version_id": "v-<hash>",
  "parent_version": "v-<parent_hash>",
  "branch_id": "main",
  "timestamp": "ISO-8601",
  "topic_label": "database architecture discussion",
  "active_memories": ["m-001", "m-005", "m-073"],
  "warm_memories": ["m-002-summary", "m-012-summary"],
  "decision_log": [
    {"action": "evict", "memory": "m-012", "reason": "Low relevance (0.18)", "score": 0.18},
    {"action": "page_in", "memory": "m-073", "reason": "High relevance to query (0.94)", "score": 0.94}
  ]
}
```

**Rollback:** Load a previous version's manifest and reconstruct context from the referenced memory blobs.
**Branch:** Create a new branch_id, forking from the current version. Subsequent commits on this branch are independent.

---

## Proposed Tech Stack

### Backend
| Component | Technology | Rationale |
|---|---|---|
| **Language** | Python 3.11+ | Ecosystem maturity for ML/AI/NLP tooling |
| **API Framework** | FastAPI | Async, fast, auto-docs (Swagger), type hints |
| **Metadata DB** | SQLite (via SQLAlchemy) | Zero-config, file-based, sufficient for prototype. Swap to PostgreSQL for production. |
| **Vector DB** | ChromaDB | Lightweight, embedded, Python-native. No external server needed. |
| **Embeddings** | `text-embedding-3-small` (OpenAI) or `all-MiniLM-L6-v2` (local via sentence-transformers) | Cost vs. quality tradeoff. Local model for development, OpenAI for benchmarks. |
| **LLM Provider** | OpenAI API (`gpt-4o-mini` for compression/scoring, `gpt-4o` for generation) | Best-documented API. Abstraction layer allows swapping. |
| **Token Counter** | `tiktoken` | Accurate, model-specific token counting. |
| **Raw Storage** | Local filesystem (JSON blobs) | Simple, sufficient for prototype. Each memory stored as `{memory_id}.json`. |

### Frontend
| Component | Technology | Rationale |
|---|---|---|
| **Framework** | React (Vite) | Component-based, large ecosystem |
| **Styling** | CSS (custom design system) | Full control over the transparency dashboard aesthetic |
| **State Management** | React Context + hooks | Sufficient for prototype complexity |
| **Communication** | REST (fetch) + optional WebSocket for streaming | Simple, debuggable |

### Infrastructure (Development)
| Component | Technology |
|---|---|
| **Package Management** | pip + requirements.txt (or Poetry) |
| **Dev Server** | Uvicorn |
| **Version Control** | Git |
| **Containerization** | Docker Compose (optional, for demo deployment) |

---

## Minimum Viable Product (MVP) — Exact Deliverable

### What the MVP IS:

A **web application** consisting of:

#### 1. Chat Interface
- A standard chat UI where the user converses with an AI agent.
- Messages are sent through MemOS before reaching the LLM.
- Responses are returned with attached memory operation metadata.

#### 2. Memory Transparency Panel (Side Panel)
A real-time sidebar showing:
- **Current Memory State:** List of all memories with their tier (HOT 🔥 / WARM 🌤️ / COLD ❄️ / ARCHIVE 📦), topic label, and score.
- **Page Fault Log:** Every retrieval event — what was requested, what was found, what was evicted, and why.
- **Decision Log:** Every eviction/compression decision with the score breakdown and plain-English reason.
- **Token Stats:** Current active context size (tokens), budget used (%), total tokens saved vs. full-history baseline.

#### 3. Version History Panel
- A visual commit timeline showing the chain of memory states.
- Click any version to inspect what the memory looked like at that point.
- **Rollback button:** Restore the agent's memory to any previous version.
- **Branch button:** Fork memory from any version into a new branch.
- Branch switching via dropdown.

#### 4. User Controls
- **Pin/Unpin** any memory (prevent eviction).
- **Force Evict** any memory manually.
- **Force Restore** any archived memory.
- **Expand** a compressed (WARM) memory to see the original verbatim text.

#### 5. Benchmark Dashboard
A dedicated page showing head-to-head comparison results:
- **MemOS vs. Full History vs. Sliding Window**
- Metrics displayed: Tokens per turn, cumulative cost, latency per turn, factual recall accuracy.
- Presented as charts (line graphs for token/cost growth over conversation length, bar charts for accuracy).

### What the MVP is NOT:
- ❌ Not a production-ready SaaS product
- ❌ Not a multi-user system (single session prototype)
- ❌ Not a real-time collaborative tool
- ❌ Not a system that trains or fine-tunes models
- ❌ Not a replacement for RAG — it is a **layer above** RAG that adds lifecycle management

### MVP Demo Script (The "Killer Demo"):

```
1. Start a fresh conversation. Chat naturally for 15-20 turns about a
   software project (establish: "We use PostgreSQL", "Auth uses JWT",
   "Frontend is React", etc.)

2. Continue chatting for 20+ more turns about unrelated topics
   (debugging, testing, deployment). Watch the Memory Panel as early
   memories move from HOT → WARM → COLD.

3. Ask: "What database are we using and why did we choose it?"

4. WATCH: MemOS triggers a Semantic Page Fault. The transparency panel
   shows:
   - Page Fault #N detected
   - Memory M-007 ("PostgreSQL decision") retrieved from COLD storage
   - Memory M-031 ("unrelated debugging") evicted (score: 0.12)
   - Context: 3,200 → 2,800 tokens
   - Reason: Semantic relevance 0.91

5. The AI answers correctly using the retrieved memory.

6. Show the Version History: 40+ commits, each with a topic label.
   Click version V5 to see what memory looked like at turn 5.

7. Click "Rollback to V5" — memory resets to that state.

8. Show the Benchmark page: MemOS used 45% fewer tokens than
   full-history, with 95% factual recall accuracy.
```

### Evaluation Corpus

A **pre-scripted synthetic conversation** of 200+ messages across 3-4 topic shifts, with:
- 10 "planted facts" introduced at specific early turns
- 10 "recall questions" asked at late turns referencing those facts
- 1 "drift scenario" where the conversation is deliberately steered off-topic

This corpus is used identically across all three systems (MemOS, Full History, Sliding Window) to ensure fair comparison.

---

## Risk Mitigation Summary

| Risk | Mitigation |
|---|---|
| Scoring weights produce bad evictions | Run ablation experiments; log every decision for debugging; allow user override (pin) |
| Compression loses critical info | Always keep original; never chain-summarize; evaluate recall on compressed vs. verbatim |
| Page fault misses relevant memory | Tune retrieval threshold; increase K; log misses for analysis |
| Version chain grows too large | Lightweight commits (manifest only, not full data copies); periodic garbage collection of orphaned blobs |
| Demo doesn't show clear improvement | Pre-design the evaluation corpus to have clear long-distance dependencies that sliding-window will fail on |
| Scope creep | Strict P0/P1/P2 prioritization; merge, prefetching, and auto-drift-detection are P2 stretch goals |

---

*This blueprint is designed to serve as the core input context for generating the formal MemOS Project Synopsis.*
