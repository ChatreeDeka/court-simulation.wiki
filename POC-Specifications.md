# ChatreeDeka — Thai Civil Courtroom Simulator
## POC Technical Specification (CLI, State-Gate Architecture)

**Version:** 0.2-POC  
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
Routing all model calls through a single gateway interface means the Ollama endpoint is substitutable by a config string change. This decouples model experimentation from orchestration logic, which is the correct property for a POC where model selection is still an open variable.

**Pydantic for output validation is appropriate and composable.**  
Enforcing a structured schema — requiring at minimum one `มาตรา` citation per legal turn — is a well-defined parsing problem. Pydantic handles it without adding a heavyweight dependency, and the constraint is easy to evolve without touching orchestration code.

**LlamaIndex for RAG is suitable given the corpus structure.**  
The Thai Civil and Commercial Code is section-delimited, which maps cleanly to LlamaIndex's node structure. Chunking by `มาตรา` boundary (rather than by token count) preserves the semantic integrity of each legal rule and avoids retrieval artifacts caused by cross-section splits.

---

### 1.2 Areas for Improvement

**The Validation Node needs a defined fallback depth.**  
The "Re-try or Objection loop" is underspecified. Without a maximum retry count and a deterministic fallback — after two failed validation attempts, the Judge node automatically issues an objection and advances the phase — the graph can enter a live-lock state at the CLI. This must be a fixed parameter in the state schema, not a runtime decision.

**`interrupt_before` placement must be role-specific, not universal.**  
Only nodes where the corresponding `_mode == "manual"` should be interrupted. A shared interrupt condition applied globally would block AI turns unnecessarily. Interrupts are suppressed entirely in `train` mode.

**LlamaIndex retrieval latency at the CLI is a user-experience concern.**  
Each validation pass involves a vector retrieval call against the TCCC corpus. Synchronous blocking is acceptable for the POC, but perceived latency per turn will be 3–8 seconds depending on hardware and Ollama response time.

**Thai-language tokenization is a first-class risk, not a footnote.**  
BGE-M3 handles Thai, but retrieval quality degrades meaningfully without word-boundary pre-segmentation. `pythainlp` with `newmm` must be specified in the embedding pipeline explicitly.

**The "Auditor" role requires a defined sequential loading strategy.**  
Running all four model instances concurrently under a 12 GB VRAM constraint is not feasible. Ollama manages its own model loading, but the spec must enforce that only one model is invoked at a time per turn. The `evaluator` (Qwen-2.5-7B) runs only at session end inside `summary_node`, not per-turn.

---

## 2. POC Technical Specification

### 2.1 Objectives

This POC demonstrates that a graph-based state machine can enforce Thai civil procedural sequence across a three-role simulation (Judge, Prosecutor, Defender) while supporting hybrid Manual/AI role assignment, per-turn legal citation validation, MARL-based policy training via MARTI, and a post-trial summary report. All inference uses locally-served models via Ollama.

**Success criteria:**
- The graph correctly enforces turn order across all six role-assignment permutations (3 roles × Manual/AI).
- A statement lacking a `มาตรา` citation is rejected by the Validation Node before reaching the transcript.
- Manual operator input is injected into graph state equivalently to AI-generated output.
- At least one full trial phase (Opening → Examination → Closing) completes without graph-level errors.
- `summary_node` produces a verdict with confidence level and per-role compliance rates for a known test case.
- `train` mode completes three headless episodes, logs reward signals, and exits without error.

---

### 2.2 Technology Stack

| Layer | Primary | Notes |
|---|---|---|
| Orchestration | LangGraph | StateGraph with typed nodes and conditional edges |
| CLI Interface | Typer | Single-file entry point; no web server required |
| LLM Gateway | LiteLLM | Routes all inference to local Ollama; model swapped via config string |
| Local Model Server | Ollama | Serves all four models; manages VRAM loading independently |
| MARL Training | MARTI (TsinghuaC3I) | LLM-based multi-agent reinforced training; self-play over StateGraph |
| Output Validation | Pydantic v2 | Schema enforcement on every agent turn |
| Legal RAG | LlamaIndex | Vector index over TCCC; section-boundary chunking |
| Embedding Model | BGE-M3 (via `FlagEmbedding`) | Multilingual; handles Thai with acceptable recall |
| Thai Tokenization | PyThaiNLP (`newmm`) | Pre-segmentation before embedding |
| Vector Store | ChromaDB (local) | Persistent on disk; no external service required |
| Observability | LangSmith | Optional; toggled via config; traces node execution and LLM calls |

**Runtime prerequisites:** Ollama must be running locally with the following models pulled:
```bash
ollama pull deepseek-r1:8b
ollama pull llama3.2:3b
ollama pull qwen2.5:7b-instruct
```

---

### 2.3 Execution Modes

The CLI exposes three modes via `--mode`. The default is `run`.

| Mode | Human input | Model update (MARTI) | Summary report | Primary use |
|---|---|---|---|---|
| `run` | Any mix of manual/AI | No | Yes | Interactive simulation, legal practice, ad-hoc testing |
| `train` | None — headless only | Yes | No (logged only) | Automated MARTI self-play rollouts; bulk policy updates |
| `coached` | Any mix of manual/AI | Yes | Yes | Human expert participates; model learns from the episode |

**`run`** is the standard interactive session. Role assignments are set by flags. The summary report is printed at session end and written to the JSON log.

**`train`** runs the StateGraph headlessly. All roles are forced to `ai` regardless of flags. `interrupt_before` is suppressed. Episode outcomes (verdict + per-role compliance rates) are passed to MARTI as reward signals. Summary output is written to the training log only, not the CLI.

**`coached`** is equivalent to `run` in terms of human input and summary output, but additionally feeds the episode outcome to MARTI as a reward signal. This enables imitation-from-interaction: a domain expert (e.g., a practising lawyer) plays one role, and the model on the opposing side learns from the episode. This is architecturally the same as `run` with a single `episode_reward` write at verdict time.

---

### 2.4 Graph State Schema

The trial state is a single typed `TypedDict` passed through every node. Nodes read from and write to this object; edges evaluate it to determine routing.

```python
from typing import Literal, Optional
from typing_extensions import TypedDict

class TrialState(TypedDict):
    # Identity
    case_id: str
    mode: Literal["run", "train", "coached"]
    phase: Literal[
        "opening_prosecution",
        "opening_defense",
        "direct_examination",
        "cross_examination",
        "closing_prosecution",
        "closing_defense",
        "verdict",
        "summary"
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

    # Post-trial outputs
    episode_reward:  Optional[float]   # Populated at verdict; consumed by MARTI in train/coached
    summary:         Optional[dict]    # Populated by summary_node; see §2.7 for schema
```

---

### 2.5 Node Definitions

**`prosecutor_node`**  
If `prosecutor_mode == "manual"` and `mode != "train"`, the graph pauses via `interrupt_before` and the CLI prompts the operator for input. Input is written to `pending_statement`. Otherwise, LiteLLM calls the Prosecutor model (Ollama `llama3.2:3b`) with case facts, current transcript, and top-3 RAG-retrieved TCCC sections as context.

**`defender_node`**  
Mirrors `prosecutor_node` with the Defender model (`llama3.2:3b`) and an adversarial system prompt.

**`judge_node`**  
If `judge_mode == "manual"` and `mode != "train"`, the operator provides a ruling via CLI. Otherwise, the Judge model (`deepseek-r1:8b`) generates a ruling with Chain-of-Thought reasoning. At verdict phase, the Judge receives the full transcript plus TCCC retrieval context. The retrieval context is assembled as `[transcript_context, tccc_context]` — this is a named extension point; `deka_context` is appended here in the full implementation when the Deka corpus is available.

**`validation_node`**  
Receives `pending_statement`. Executes two checks in sequence:

1. **Citation check (Pydantic):** Parses for at least one `มาตรา\s*\d+` or `ม\.\s*\d+` match. Fails if absent.
2. **Factual grounding check (LlamaIndex):** Queries the TCCC index by cited section number via `section_lookup()`. Verifies the retrieved section text is consistent with the claim.

On pass, appends to `transcript`. On fail, increments `retry_count` and routes back to the originating speaker node. If `retry_count >= max_retries`, routes to `judge_node` for an automatic objection ruling and phase advancement. `retry_count` resets to 0 on phase advancement.

**`summary_node`**  
Runs after verdict. Reads the full `transcript` and the Judge's verdict CoT output. Executes:

1. **Verdict outcome:** Extracts the winning side from the Judge's ruling. If the Judge's ruling reflects a compromise between both parties, `confidence = 0.5`. Otherwise, confidence is derived from the proportion of cited sections that supported the winning side's arguments across the transcript.
2. **Per-role compliance rate:** Calls the evaluator model (`qwen2.5:7b-instruct` via Ollama) once per role with that role's turns from the transcript. The evaluator returns a validity score per turn. Compliance rate = valid turns / total turns, reported separately for Prosecutor and Defender.
3. Writes the structured result to `TrialState.summary` and, if `mode != "train"`, prints it to the CLI and appends it to the JSON log.
4. If `mode` is `train` or `coached`, writes `episode_reward` derived from the compliance rates and verdict outcome for MARTI consumption.

**`phase_router`**  
A conditional edge function that is the sole location where phase-advancement logic lives. Not embedded in agent nodes.

---

### 2.6 Edge Logic and Procedural Enforcement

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
    → summary_node
      → END
```

`objection_check` is a conditional edge evaluated after every validation pass. If `objection_pending == True`, `judge_node` is inserted before the next speaker regardless of current phase.

---

### 2.7 Summary Report Schema

`TrialState.summary` is written by `summary_node` and follows this structure:

```python
{
    "case_id": str,
    "mode": str,
    "verdict": {
        "winner":     Literal["prosecution", "defense", "compromise"],
        "confidence": float,   # 0.0–1.0; 0.5 if compromise
        "reasoning":  str      # Extracted from Judge CoT output
    },
    "compliance": {
        "prosecutor": {
            "valid_turns": int,
            "total_turns": int,
            "rate":        float
        },
        "defender": {
            "valid_turns": int,
            "total_turns": int,
            "rate":        float
        }
    },
    "episode_reward": float    # Present only in train/coached modes
}
```

**CLI display (run and coached modes):**
```
═══════════════════════════════════════════
 TRIAL SUMMARY — Case ID: <case_id>
═══════════════════════════════════════════
 Verdict:     Prosecution wins  (confidence: 0.74)
 Reasoning:   <Judge CoT excerpt>

 Compliance Rates
   Prosecutor:  8 / 10 valid turns  (0.80)
   Defender:    6 / 10 valid turns  (0.60)
═══════════════════════════════════════════
```

---

### 2.8 HITL Interrupt Pattern

`interrupt_before` is conditional per node and suppressed entirely in `train` mode:

```python
def should_interrupt(state: TrialState, node_name: str) -> bool:
    if state.get("mode") == "train":
        return False
    return state.get(f"{node_name}_mode") == "manual"
```

On interrupt, the CLI reads operator input via `typer.prompt()`, calls `graph.update_state(thread_id, {"pending_statement": operator_input})`, then `graph.resume()`. State persistence is handled by LangGraph's `MemorySaver` checkpoint.

---

### 2.9 RAG Configuration

**Chunking:** One LlamaIndex node per `มาตรา`. Section numbers stored as node metadata for exact-match lookup during validation.

**Retrieval at inference:** Top-3 sections injected into the agent system prompt per turn. Validation Node queries by section number directly via `section_lookup()`, bypassing semantic search.

**Judge verdict retrieval:** Assembles `[transcript_context, tccc_context]`. The slot for `deka_context` is reserved as a named extension point; no code changes to `judge_node` or the graph are required when the Deka index is added in the full implementation.

**Embedding pipeline:**
```
Raw TCCC text (PDF/HTML)
  → PyThaiNLP word segmentation (newmm)
  → Section boundary split
  → BGE-M3 embedding
  → ChromaDB storage (persistent, local)
```

---

### 2.10 Model Configuration

```yaml
# config/config.yaml

models:
  prosecutor: "ollama/llama3.2:3b"
  defender:   "ollama/llama3.2:3b"
  judge:      "ollama/deepseek-r1:8b"
  evaluator:  "ollama/qwen2.5:7b-instruct"

inference:
  max_tokens:    512
  temperature:   0.3

monitoring:
  langsmith_enabled: false          # Set to true to enable LangSmith tracing
  langsmith_project: "chatree-deka-poc"
  # Requires LANGCHAIN_API_KEY and LANGCHAIN_TRACING_V2=true in .env
  # If langsmith_enabled is true but LANGCHAIN_API_KEY is absent,
  # the application logs a warning and continues without tracing.

training:
  marti_config: "config/marti_config.yaml"
  reward_weights:
    verdict:    0.6    # Share of reward from episode verdict outcome
    compliance: 0.4    # Share of reward from per-role compliance rate
```

Ollama manages VRAM loading independently. The `evaluator` model is only invoked once per episode (inside `summary_node`) and does not overlap with agent inference turns.

---

### 2.11 CLI Interface

```bash
python -m chatree_deka simulate \
  --case-file   case.json \
  --mode        [run|train|coached] \
  --prosecutor  [manual|ai] \
  --defender    [manual|ai] \
  --judge       [manual|ai]
```

`--mode` defaults to `run`. In `train` mode, role flags are accepted but ignored — all roles are forced to `ai`.

**Session prompt (run / coached):**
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

### 2.12 MARTI Integration

MARTI wraps the StateGraph as a multi-agent reinforcement learning environment. The training loop lives in `training/` and interacts with the graph only through `builder.py` — it does not import from `graph/nodes/` directly.

**Environment wrapper (`training/environment.py`):**  
Exposes the StateGraph as a MARTI-compatible environment. One episode = one complete trial from `opening_prosecution` to `summary_node`. The environment resets `TrialState` between episodes using a case file sampled from `cases/`.

**Reward function (`training/reward.py`):**  
Called by `summary_node` in `train` and `coached` modes. Computes `episode_reward` as a weighted sum of verdict outcome and compliance rates, using weights from `config.yaml`. The Prosecutor agent receives a positive reward if it wins; the Defender agent if it wins. Both receive a partial reward proportional to their compliance rate regardless of verdict.

```python
def compute_reward(summary: dict, role: Literal["prosecutor", "defender"]) -> float:
    verdict_reward    = 1.0 if summary["verdict"]["winner"] == role else 0.0
    compliance_reward = summary["compliance"][role]["rate"]
    w = config.training.reward_weights
    return w.verdict * verdict_reward + w.compliance * compliance_reward
```

**Self-play loop (`training/train.py`):**  
Entry point for `--mode train`. Runs N headless episodes (configurable in `marti_config.yaml`), passes `episode_reward` to MARTI after each episode, and checkpoints the updated policy weights to `models/checkpoints/`.

**Extensibility note:** The reward function, episode sampling strategy, and policy checkpoint format are the three extension points for the full MARL implementation. None of these require changes to the graph, nodes, or agents.

---

### 2.13 Known Limitations and Deferred Items

| Item | POC Status | Planned Resolution |
|---|---|---|
| Thai Deka corpus (Supreme Court rulings) | Not included; TCCC only. Extension point named in `judge_agent.py`. | Full implementation |
| Web / chat interface | Not applicable | Web deployment phase |
| Stochastic Judge Model | Deterministic prompted reasoning only | Full implementation |
| Full MARL convergence | POC validates the training loop runs; convergence requires many episodes beyond POC scope | Full implementation |
| Concurrent multi-agent reads (ChromaDB) | ChromaDB serializes concurrent reads; acceptable for sequential POC | Migrate to Qdrant in full implementation |

---

### 2.14 POC Exit Criteria

The POC is complete when, under a single test run with a prepared civil contract dispute case:

1. A three-phase trial (Opening → Examination → Closing) completes across all six role-configuration permutations without graph errors.
2. Three deliberately un-cited statements are each rejected by the Validation Node and do not appear in the final transcript.
3. One mid-trial `/evidence` injection is processed without restarting the session; subsequent AI turns reflect the updated case facts.
4. `summary_node` produces a verdict with a confidence level and per-role compliance rates that match a manually verified ground truth on the sample transcript.
5. `train` mode completes three headless episodes, logs a reward signal per episode, and exits without error.
6. The full transcript and summary are written to a structured JSON log at session end.

---

## 3. Repository Structure

```
chatree-deka/
│
├── .github/
│   └── copilot-instructions.md        # Symlink → docs/copilot-instructions.md
│
├── config/
│   ├── config.yaml                    # Models, inference params, monitoring, training weights
│   └── marti_config.yaml              # MARTI self-play episodes, policy checkpoint path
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
├── models/
│   └── checkpoints/                   # MARTI policy checkpoints (git-ignored)
│
├── src/
│   └── chatree_deka/
│       ├── __init__.py
│       │
│       ├── cli.py                     # Typer entry point; --mode flag; HITL loop
│       │
│       ├── state.py                   # TrialState TypedDict — single source of truth
│       │
│       ├── graph/
│       │   ├── __init__.py
│       │   ├── builder.py             # Assembles StateGraph; registers nodes and edges
│       │   ├── edges.py               # phase_router, objection_check, validation_route
│       │   └── nodes/
│       │       ├── __init__.py
│       │       ├── prosecutor.py      # prosecutor_node (manual + AI; mode-aware)
│       │       ├── defender.py        # defender_node  (manual + AI; mode-aware)
│       │       ├── judge.py           # judge_node     (manual + AI; verdict retrieval)
│       │       ├── validation.py      # validation_node (Pydantic + LlamaIndex)
│       │       └── summary.py         # summary_node (verdict confidence + compliance rates)
│       │
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── base.py                # LiteLLM call; single entry point for all Ollama calls
│       │   ├── prosecutor_agent.py    # System prompt; RAG context assembly (prosecution)
│       │   ├── defender_agent.py      # System prompt; adversarial RAG context
│       │   ├── judge_agent.py         # System prompt; verdict context: transcript + TCCC
│       │   │                          #   Extension point: + deka_context (full implementation)
│       │   └── evaluator_agent.py     # System prompt; per-turn validity scoring (qwen2.5:7b)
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
│           └── transcript_writer.py   # Write transcript + summary → JSON log at session end
│
├── training/
│   ├── __init__.py
│   ├── environment.py                 # StateGraph as MARTI-compatible env; episode reset logic
│   ├── reward.py                      # compute_reward(); reads summary dict from TrialState
│   └── train.py                       # --mode train entry point; MARTI self-play loop
│
├── scripts/
│   ├── build_index.py                 # One-time: chunker → indexer → populate chroma_db/
│   └── run_poc_test.py                # Automated acceptance test (POC exit criteria §2.14)
│
├── tests/
│   ├── unit/
│   │   ├── test_state.py              # TrialState field validation
│   │   ├── test_edges.py              # Edge routing with mock TrialState dicts
│   │   ├── test_validation.py         # citation_check and grounding_check unit tests
│   │   ├── test_chunker.py            # Section-boundary chunking correctness
│   │   ├── test_summary.py            # summary_node output schema and confidence logic
│   │   └── test_reward.py             # compute_reward() with known summary fixtures
│   └── integration/
│       └── test_graph_flow.py         # Full graph run with mocked LLM calls; all three modes
│
├── docs/
│   ├── copilot-instructions.md        # Copilot workspace instructions (source of truth)
│   └── poc_spec.md                    # This document
│
├── pyproject.toml
├── requirements.txt
├── .env.example                       # LANGCHAIN_API_KEY, LANGCHAIN_TRACING_V2 placeholders
└── .gitignore                         # Excludes: data/chroma_db/, models/checkpoints/, .env
```

---

### 3.1 Module Responsibilities

**`state.py`** — The single definition of `TrialState`. All nodes import from here. No other file defines state fields.

**`graph/builder.py`** — The only file that calls `StateGraph()`, adds nodes, and adds edges. Contains no logic itself.

**`graph/edges.py`** — All conditional routing logic lives here. `phase_router`, `objection_check`, and `validation_route` are pure functions. No LLM calls, no I/O.

**`graph/nodes/*.py`** — Each node reads from `TrialState`, calls into `agents/` or `validation/`, writes its output field back to state, and returns a partial state dict. Nodes do not call other nodes directly.

**`graph/nodes/summary.py`** — Reads the completed `transcript` and Judge verdict. Calls `evaluator_agent.py` for compliance scoring. Writes `summary` and, in `train`/`coached` modes, `episode_reward`. Does not mutate any trial-phase state fields.

**`agents/base.py`** — The single entry point for all LiteLLM/Ollama calls. Individual agent files call `base.generate(model_key, messages)` and do not import `litellm` directly.

**`agents/judge_agent.py`** — Assembles verdict context as `[transcript_context, tccc_context]`. The `deka_context` slot is a named placeholder; appending it here is the only change required to enable Deka retrieval in the full implementation.

**`rag/retriever.py`** — Exposes exactly two public functions: `semantic_search(query, top_k)` for agent context, and `section_lookup(section_numbers: list[int])` for validation. Nothing outside `rag/` imports from `chromadb` directly.

**`validation/checker.py`** — `citation_check(statement: str) -> CheckResult` and `grounding_check(statement: str, citations: list[int]) -> CheckResult`. Pure functions; independently testable without a graph instance.

**`training/environment.py`** — Wraps the StateGraph as a MARTI-compatible environment. Imports from `graph/builder.py` only. Does not import from `graph/nodes/` directly.

**`training/reward.py`** — `compute_reward(summary: dict, role: str) -> float`. Pure function; reads from the summary dict, not from `TrialState` directly. Independently testable.

**`io/transcript_writer.py`** — Writes the full `transcript` list and the `summary` dict to a JSON log. Called from `cli.py` at session end; not from inside the graph.

---

*Document scope: POC architecture only. Figures, UI mockups, and evaluation metrics from the full SRS (Chapters 3–5) apply to the production system and are not reproduced here.*