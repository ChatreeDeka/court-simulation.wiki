# ChatreeDeka — Thai Civil Courtroom Simulator
## POC Technical Specification (CLI, State-Gate Architecture)

**Version:** 0.1-POC  
**Project:** ChatreeDeka — Kasetsart University, Department of Computer Engineering  
**Scope:** Proof-of-Concept only. This document does not describe production deployment.

---

## 1. Approach Assessment

### 1.1 Strengths

**State machine is the correct abstraction for procedural compliance.**  
Thai civil procedure is a finite, ordered set of permissible actions. A `StateGraph` (LangGraph) encodes that ordering as directed edges, which means procedural violations become structural impossibilities rather than output-quality problems. An unconstrained chat loop has no mechanism to prevent a Defense node from speaking during Plaintiff examination — it would require relying on the LLM to self-police sequence, which is unreliable.

**`interrupt_before` is a well-matched mechanism for HITL control.**  
LangGraph's checkpoint-and-resume pattern preserves full graph state between a pause and a resume. When the operator is acting as manual Prosecutor, the internal trial state (transcript accumulation, phase marker, agent history) is held intact while waiting for CLI input. There is no need to reconstruct context on resume, which is the dominant failure mode of naive session management.

**LiteLLM as an inference gateway is architecturally sound for a POC.**  
Routing all model calls through a single gateway interface means the Hugging Face endpoint (via `huggingface_hub` or a local `llama-cpp-python` server) is substitutable by a config change. This decouples model experimentation from orchestration logic, which is the correct property for a POC where model selection is still an open variable.

**Pydantic for output validation is appropriate and composable.**  
Enforcing a structured schema — requiring at minimum one `มาตรา` citation per legal turn — is a well-defined parsing problem. Pydantic handles it without adding a heavyweight dependency, and the constraint is easy to evolve without touching orchestration code.

**LlamaIndex for RAG is suitable given the corpus structure.**  
The Thai Civil and Commercial Code is section-delimited, which maps cleanly to LlamaIndex's node structure. Chunking by `มาตรา` boundary (rather than by token count) preserves the semantic integrity of each legal rule and avoids retrieval artifacts caused by cross-section splits.

---

### 1.2 Areas for Improvement

**MARL is not a POC concern and should be explicitly deferred.**  
The SRS specifies MARL-trained Defender and Plaintiff agents. The proposed POC correctly avoids training new models, but the specification should make this tradeoff explicit: the POC uses prompted Hugging Face models as stand-ins. Conflating the two risks ambiguous success criteria.

**The Validation Node needs a defined fallback depth.**  
The "Re-try or Objection loop" is underspecified. Without a maximum retry count and a deterministic fallback — after two failed validation attempts, the Judge node automatically issues an objection and advances the phase — the graph can enter a live-lock state at the CLI. This must be a fixed parameter in the state schema, not a runtime decision.

**`interrupt_before` placement must be role-specific, not universal.**  
Only nodes where the corresponding `_mode == "manual"` should be interrupted. A shared interrupt condition applied globally would block AI turns unnecessarily.

**LlamaIndex retrieval latency at the CLI is a user-experience concern.**  
Each validation pass involves a vector retrieval call against the TCCC corpus. Synchronous blocking is acceptable for the POC, but perceived latency per turn will be 3–8 seconds depending on hardware and embedding model size.

**Thai-language tokenization is a first-class risk, not a footnote.**  
BGE-M3 handles Thai, but retrieval quality degrades meaningfully without word-boundary pre-segmentation. `pythainlp` with `newmm` must be specified in the embedding pipeline explicitly.

**The "Auditor" role is underspecified for the POC scope.**  
Running four model instances concurrently under a 12 GB VRAM constraint is not feasible. The POC uses a sequential load strategy: load, infer, and unload each model per turn. The Qwen-2.5-7B Auditor is replaced by the Pydantic + LlamaIndex Validation Node in the POC.

---

## 2. POC Technical Specification

### 2.1 Objectives

This POC demonstrates that a graph-based state machine can enforce Thai civil procedural sequence across a three-role simulation (Judge, Prosecutor, Defender) while supporting hybrid Manual/AI role assignment and per-turn legal citation validation. No model training is performed. All inference uses pre-trained models sourced from Hugging Face.

**Success criteria:**
- The graph correctly enforces turn order across all six role-assignment permutations (3 roles × Manual/AI).
- A statement lacking a `มาตรา` citation is rejected by the Validation Node before reaching the transcript.
- Manual operator input is injected into graph state equivalently to AI-generated output.
- At least one full trial phase (Opening → Examination → Closing) completes without graph-level errors.

---

### 2.2 Technology Stack

| Layer | Primary | Notes |
|---|---|---|
| Orchestration | LangGraph | StateGraph with typed nodes and conditional edges |
| CLI Interface | Typer | Single-file entry point; no web server required |
| LLM Gateway | LiteLLM | Abstracts Hugging Face endpoint; model swapped via config string |
| Output Validation | Pydantic v2 | Schema enforcement on every agent turn |
| Legal RAG | LlamaIndex | Vector index over TCCC; section-boundary chunking |
| Embedding Model | BGE-M3 (via `FlagEmbedding`) | Multilingual; handles Thai with acceptable recall |
| Thai Tokenization | PyThaiNLP (`newmm`) | Pre-segmentation before embedding |
| Vector Store | ChromaDB (local) | Persistent on disk; no external service required |

All inference runs locally. Hugging Face model weights are downloaded once and cached.

---

### 2.3 Graph State Schema

The trial state is a single typed `TypedDict` passed through every node. Nodes read from and write to this object; edges evaluate it to determine routing.

```python
from typing import Literal, Optional
from typing_extensions import TypedDict

class TrialState(TypedDict):
    # Identity
    case_id: str
    phase: Literal[
        "opening_prosecution",
        "opening_defense",
        "direct_examination",
        "cross_examination",
        "closing_prosecution",
        "closing_defense",
        "verdict"
    ]

    # Role assignment
    judge_mode:      Literal["manual", "ai"]
    prosecutor_mode: Literal["manual", "ai"]
    defender_mode:   Literal["manual", "ai"]

    # Content
    case_facts:        str
    transcript:        list[dict]   # {"role": str, "content": str, "valid": bool}
    pending_statement: Optional[str]

    # Validation state
    validation_result: Optional[Literal["pass", "fail"]]
    validation_reason: Optional[str]
    retry_count:  int
    max_retries:  int               # Fixed at 2 in POC config

    # Control flow
    objection_pending: bool
    current_speaker:   Literal["judge", "prosecutor", "defender"]
```

---

### 2.4 Node Definitions

**`prosecutor_node`**  
If `prosecutor_mode == "manual"`, the graph pauses via `interrupt_before` and the CLI prompts the operator for input. Input is written to `pending_statement`. If `"ai"`, LiteLLM calls the Prosecutor model with case facts, current transcript, and top-3 RAG-retrieved TCCC sections as context.

**`defender_node`**  
Mirrors `prosecutor_node` with the Defender model and an adversarial system prompt.

**`judge_node`**  
If `judge_mode == "manual"`, the operator provides a ruling via CLI. If `"ai"`, the Judge model generates a ruling with Chain-of-Thought reasoning visible in the CLI output.

**`validation_node`**  
Receives `pending_statement`. Executes two checks in sequence:

1. **Citation check (Pydantic):** Parses for at least one `มาตรา\s*\d+` match. Fails if absent.
2. **Factual grounding check (LlamaIndex):** Queries the TCCC index by cited section number. Verifies the retrieved section text is consistent with the claim.

On pass, appends to `transcript`. On fail, increments `retry_count` and routes back to the originating speaker node. If `retry_count >= max_retries`, routes to `judge_node` for an automatic objection ruling and phase advancement.

**`phase_router`**  
A conditional edge function that is the sole location where phase-advancement logic lives. Not embedded in agent nodes.

---

### 2.5 Edge Logic and Procedural Enforcement

```
START
  → prosecutor_node   (phase: opening_prosecution)
    → validation_node
      → [pass]                   phase_router → defender_node
      → [fail, retry < max]      prosecutor_node
      → [fail, retry >= max]     judge_node (auto-objection)
  → defender_node   (phase: opening_defense)
    → validation_node
      → [pass]                   phase_router → prosecutor_node (direct_examination)
      ...
  → judge_node   (phase: verdict)
    → END
```

`objection_check` is a conditional edge evaluated after every validation pass. If `objection_pending == True`, `judge_node` is inserted before the next speaker regardless of current phase.

---

### 2.6 HITL Interrupt Pattern

`interrupt_before` is conditional per node:

```python
def should_interrupt(state: TrialState, node_name: str) -> bool:
    return state.get(f"{node_name}_mode") == "manual"
```

On interrupt, the CLI reads operator input via `typer.prompt()`, calls `graph.update_state(thread_id, {"pending_statement": operator_input})`, then `graph.resume()`. State persistence is handled by LangGraph's `MemorySaver` checkpoint.

---

### 2.7 RAG Configuration

**Chunking:** One LlamaIndex node per `มาตรา`. Section numbers stored as node metadata for exact-match lookup during validation.

**Retrieval at inference:** Top-3 sections injected into the agent system prompt per turn. Validation Node queries by section number directly, bypassing semantic search.

**Embedding pipeline:**
```
Raw TCCC text (PDF/HTML)
  → PyThaiNLP word segmentation (newmm)
  → Section boundary split
  → BGE-M3 embedding
  → ChromaDB storage (persistent, local)
```

---

### 2.8 Model Configuration

```yaml
# config/config.yaml
models:
  prosecutor: "huggingface/meta-llama/Llama-3.2-3B-Instruct"
  defender:   "huggingface/meta-llama/Llama-3.2-3B-Instruct"
  judge:      "huggingface/deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
  # Auditor: deferred to full implementation.
  # Covered in POC by Validation Node (Pydantic + LlamaIndex).

inference:
  max_tokens:    512
  temperature:   0.3
  load_strategy: sequential   # Load one model at a time; unload after turn
```

Sequential loading is required by the 12 GB VRAM constraint. Judge and Lawyer models are never resident simultaneously.

---

### 2.9 CLI Interface

```bash
python -m chatree_deka simulate \
  --case-file   case.json \
  --prosecutor  [manual|ai] \
  --defender    [manual|ai] \
  --judge       [manual|ai]
```

**Session prompt:**
```
[PHASE: Direct Examination — Prosecutor's Turn]
Transcript context: ...
> Enter your statement (or /object, /evidence <text>, /end):
```

**Slash-commands:**

| Command | Effect on graph state |
|---|---|
| `/object` | Sets `objection_pending = True`; routes to `judge_node` on next edge |
| `/evidence <text>` | Appends to `case_facts`; resets RAG retrieval context |
| `/end` | Advances `phase` to `verdict`; triggers `judge_node` |

---

### 2.10 Known Limitations and Deferred Items

| Item | POC Status | Planned Resolution |
|---|---|---|
| MARL-trained Defender policy | Replaced by prompted Llama-3.2-3B | Full implementation phase |
| Qwen-2.5-7B Auditor | Replaced by Pydantic + LlamaIndex validation | Full implementation phase |
| Win probability / Case Predictor | Not implemented | Post-trial analysis feature |
| Thai Deka corpus (Supreme Court rulings) | Not included; TCCC only | Full implementation |
| Web / chat interface | Not applicable | Web deployment phase |
| Stochastic Judge Model | Deterministic prompted reasoning only | Full implementation |

---

### 2.11 POC Exit Criteria

The POC is complete when, under a single test run with a prepared civil contract dispute case:

1. A three-phase trial (Opening → Examination → Closing) completes across all six role-configuration permutations without graph errors.
2. Three deliberately un-cited statements are each rejected by the Validation Node and do not appear in the final transcript.
3. One mid-trial `/evidence` injection is processed without restarting the session; subsequent AI turns reflect the updated case facts.
4. The full transcript is written to a structured JSON log at session end.

---

## 3. Repository Structure

```
chatree-deka/
│
├── .github/
│   └── copilot-instructions.md        # Symlink → docs/copilot-instructions.md
│
├── config/
│   └── config.yaml                    # Model endpoints, inference params, load_strategy
│
├── data/
│   ├── raw/
│   │   └── tccc.pdf                   # Thai Civil and Commercial Code source
│   ├── processed/
│   │   └── tccc_sections.jsonl        # One record per มาตรา after chunking
│   └── chroma_db/                     # Persisted ChromaDB vector index (git-ignored)
│
├── cases/
│   └── sample_contract_dispute.json   # Prepared case input for POC exit testing
│
├── src/
│   └── chatree_deka/
│       ├── __init__.py
│       │
│       ├── cli.py                     # Typer entry point; simulate command + HITL loop
│       │
│       ├── state.py                   # TrialState TypedDict — single source of truth
│       │
│       ├── graph/
│       │   ├── __init__.py
│       │   ├── builder.py             # Assembles StateGraph; registers nodes and edges
│       │   ├── edges.py               # All conditional edge functions:
│       │   │                          #   phase_router, objection_check, validation_route
│       │   └── nodes/
│       │       ├── __init__.py
│       │       ├── prosecutor.py      # prosecutor_node (manual + AI branch)
│       │       ├── defender.py        # defender_node  (manual + AI branch)
│       │       ├── judge.py           # judge_node     (manual + AI branch)
│       │       └── validation.py      # validation_node (Pydantic + LlamaIndex)
│       │
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── base.py                # LiteLLM call + model load/unload lifecycle
│       │   ├── prosecutor_agent.py    # System prompt; RAG context assembly (prosecution)
│       │   ├── defender_agent.py      # System prompt; adversarial RAG context
│       │   └── judge_agent.py         # System prompt; CoT ruling format
│       │
│       ├── rag/
│       │   ├── __init__.py
│       │   ├── indexer.py             # Build and persist ChromaDB from tccc_sections.jsonl
│       │   ├── retriever.py           # semantic_search() and section_lookup()
│       │   └── chunker.py             # Split raw TCCC text by มาตรา boundary → JSONL
│       │
│       ├── validation/
│       │   ├── __init__.py
│       │   ├── schemas.py             # Pydantic models: StatementSchema, CitationSchema
│       │   └── checker.py             # citation_check() and grounding_check()
│       │
│       └── io/
│           ├── __init__.py
│           ├── case_loader.py         # Parse case.json → initial TrialState fields
│           └── transcript_writer.py   # Write transcript list → JSON log at session end
│
├── scripts/
│   ├── build_index.py                 # One-time: chunker → indexer → populate chroma_db/
│   └── run_poc_test.py                # Automated acceptance test (POC exit criteria)
│
├── tests/
│   ├── unit/
│   │   ├── test_state.py              # TrialState field validation
│   │   ├── test_edges.py              # Edge routing with mock TrialState dicts
│   │   ├── test_validation.py         # citation_check and grounding_check unit tests
│   │   └── test_chunker.py            # Section-boundary chunking correctness
│   └── integration/
│       └── test_graph_flow.py         # Full graph run with mocked LLM calls
│
├── docs/
│   ├── copilot-instructions.md        # Copilot workspace instructions (source of truth)
│   └── poc_spec.md                    # This document
│
├── pyproject.toml
├── requirements.txt
├── .env.example                       # HF_TOKEN placeholder — never commit .env
└── .gitignore
```

### 3.1 Module Responsibilities

**`state.py`** — The single definition of `TrialState`. All nodes import from here. No other file defines state fields.

**`graph/builder.py`** — The only file that calls `StateGraph()`, adds nodes, and adds edges. It imports node functions from `graph/nodes/` and edge functions from `graph/edges.py`. It contains no logic itself.

**`graph/edges.py`** — All conditional routing logic lives here. `phase_router`, `objection_check`, and `validation_route` are pure functions that take `TrialState` and return a node name string. No LLM calls, no I/O.

**`graph/nodes/*.py`** — Each node function reads from `TrialState`, calls into `agents/` or `validation/`, writes `pending_statement` or `validation_result` back to state, and returns a partial state dict. Nodes do not call other nodes directly.

**`agents/base.py`** — Owns the LiteLLM call and the sequential model load/unload lifecycle. Individual agent files call `base.generate(model_key, messages)` and do not import `litellm` directly.

**`rag/retriever.py`** — Exposes exactly two public functions: `semantic_search(query, top_k)` for agent context retrieval, and `section_lookup(section_numbers: list[int])` for validation. The Validation Node uses `section_lookup` only.

**`validation/checker.py`** — `citation_check(statement: str) -> CheckResult` and `grounding_check(statement: str, citations: list[int]) -> CheckResult`. Pure functions with no graph state dependency; independently testable.

**`cli.py`** — Contains the Typer app, the `simulate` command, and the HITL loop (`graph.get_state` → `typer.prompt` → `graph.update_state` → `graph.resume`). No routing or validation logic.

---

## 4. Copilot Instructions

The content below is the authoritative source for `docs/copilot-instructions.md` (symlinked from `.github/copilot-instructions.md`).

---

```markdown
# Copilot Instructions — ChatreeDeka POC

## Project context

ChatreeDeka is a CLI-based Thai civil courtroom simulator built as a proof-of-concept.
The architecture is a LangGraph StateGraph ("State-Gate" pattern). All procedural
enforcement is implemented through graph edges, not through LLM prompting. All
inference uses pre-trained Hugging Face models via LiteLLM; no model training occurs
in this repository.

The authoritative technical reference is `docs/poc_spec.md`. Read it before
generating non-trivial code. Do not infer architecture from file names alone.

---

## Architecture rules — always follow these

**1. `TrialState` is defined once in `src/chatree_deka/state.py`.**
Never define state fields in node files, edge files, or agent files. If a new field
is needed, add it to `TrialState` first and import from `state.py` everywhere else.

**2. Routing logic belongs in `graph/edges.py`.**
Node functions must not call other nodes or decide what happens next. They write to
state and return a partial dict. Edge functions read state and return a node name string.

**3. `graph/builder.py` is the only file that calls `StateGraph()`.**
It assembles the graph from imported nodes and edges. It contains no logic itself.

**4. `interrupt_before` is conditional and role-specific.**
It fires only when `state["{role}_mode"] == "manual"`. Do not add a global interrupt.
Do not interrupt AI-mode nodes.

**5. All LiteLLM calls go through `agents/base.py`.**
Individual agent files call `base.generate(model_key, messages)`. They do not import
or call `litellm` directly.

**6. Sequential model loading is required.**
`load_strategy: sequential` in `config.yaml` means one model is resident in VRAM at
a time. Do not write code that loads two models simultaneously.

**7. Validation is two discrete steps, in order.**
First `citation_check()` (Pydantic), then `grounding_check()` (LlamaIndex section
lookup). Both must pass. Do not merge them into one function or reorder them.

**8. RAG uses two distinct retrieval modes.**
`semantic_search()` is used for agent context injection at inference time.
`section_lookup()` is used in the Validation Node for precision grounding.
Do not use `semantic_search()` inside `validation_node`.

---

## File-to-responsibility map

| File | Responsibility | Do not put here |
|---|---|---|
| `state.py` | `TrialState` definition | Logic, I/O |
| `graph/builder.py` | Graph assembly | Routing logic, LLM calls |
| `graph/edges.py` | Conditional routing functions (pure) | State mutation, I/O |
| `graph/nodes/*.py` | Node execution, one role per file | Cross-node calls, routing decisions |
| `agents/base.py` | LiteLLM call + model lifecycle | Role-specific prompts |
| `agents/*.py` | System prompts, RAG context assembly | `litellm` import |
| `rag/retriever.py` | `semantic_search`, `section_lookup` | Embedding, index writes |
| `rag/chunker.py` | `มาตรา`-boundary text splitting | Embedding, retrieval |
| `validation/checker.py` | `citation_check`, `grounding_check` (pure) | Graph state, I/O |
| `cli.py` | Typer app, HITL loop, slash-command parsing | Routing logic, validation logic |

---

## Coding conventions

- Python 3.11+. Use `from __future__ import annotations` at the top of each file.
- Type-annotate all function signatures. Use `TrialState` as the parameter type for
  node and edge functions, not `dict`.
- Node functions return `dict` (partial state update). LangGraph merges this into the
  current state. Do not return a full `TrialState`.
- Edge functions return `str` (the name of the next node) or `"END"` as a string literal.
- Pydantic models live in `validation/schemas.py`. Do not define inline `BaseModel`
  subclasses in node or agent files.
- Use `loguru` for all logging. Do not use `print()` outside `cli.py`.
- All config values (`model` names, `max_retries`, `max_tokens`, `temperature`) are
  read from `config/config.yaml` via the config loader. Do not hardcode them anywhere.
- Load environment variables (e.g. `HF_TOKEN`) from `.env` using `python-dotenv`.
  Never commit `.env`. Use `.env.example` as the template.

---

## Thai language handling

- Always pre-segment Thai text with:
  `pythainlp.tokenize.word_tokenize(text, engine="newmm")`
  before passing it to any embedding function.
- Thai legal citation patterns accepted by `citation_check()`:
  - Full form: `มาตรา\s*\d+`
  - Short form: `ม\.\s*\d+`
  Both are valid. Either form satisfies the citation requirement for a turn.
- Do not use character-count or token-count chunking on Thai text.
  Chunk by `มาตรา` section boundary only, in `rag/chunker.py`.

---

## Retry and objection loop

`max_retries` is fixed at 2 in `config.yaml`. After two failed validation attempts on
the same turn:
- `retry_count` reaches `max_retries`
- `validation_route` in `graph/edges.py` routes to `judge_node`
- `judge_node` issues an automatic procedural objection and advances the phase
- `retry_count` resets to 0 in the next state update

This prevents live-lock. Do not add retry logic outside of `graph/edges.py`.

---

## What this POC does not include

Do not generate code for the following — they are deferred to the full implementation
and described in `docs/poc_spec.md § 2.10`:

- MARL, PPO, reinforcement learning, or any self-play training
- Qwen-2.5-7B Auditor or any separate hallucination-detection model
- Win probability scoring or Case Predictor output
- Thai Supreme Court (Deka) corpus retrieval
- Web interface, Streamlit, Chainlit, FastAPI, or any HTTP server
- Multi-user session management or authentication

If a request touches any of these, note that it is out of POC scope and reference
`docs/poc_spec.md § 2.10`.

---

## Test expectations

- Unit tests in `tests/unit/` use no live models. Mock all `agents/base.generate`
  calls with `unittest.mock.patch`. Edge functions and validation functions must be
  testable with plain `TrialState` dicts and no graph instance.
- Integration tests in `tests/integration/` instantiate the real graph but mock all
  LLM calls. They test graph topology and routing correctness, not model output.
- `scripts/run_poc_test.py` is the acceptance test. It exercises the POC exit criteria
  from `docs/poc_spec.md § 2.11` using the sample case file in `cases/`.
```

---

*Document scope: POC architecture only. Figures, UI mockups, and evaluation metrics from the full SRS (Chapters 3–5) apply to the production system and are not reproduced here.*