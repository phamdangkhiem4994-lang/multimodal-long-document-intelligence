# Structured Synthesis + Cross-page Provenance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Answer supported multi-requirement questions from structured data on multiple pages with independently verifiable operand and claim provenance.

**Architecture:** A deterministic synthesis module builds per-clause facts, validated Decimal calculations and claims from verified evidence. The query pipeline runs it after supplemental retrieval and before heuristic refusal; the React client renders optional provenance while preserving legacy answers.

**Tech Stack:** Python, Decimal, pytest, React 19, TypeScript, Vite.

**Spec:** `docs/superpowers/specs/2026-10-07-structured-synthesis-provenance-design.md`

## Global Constraints

- Scope: structured growth, subtraction, percentage-point differences and conjunction with directly evidenced prose; no semantic entailment claim from word overlap alone.
- Never manufacture bbox, source IDs or numeric operands; reject ambiguity, entity/metric/unit/time conflicts, zero denominators and negative-evidence conflicts.
- Keep current table cell selection, `answer`, `grounding_status`, `pages`, `evidence`, `metadata.answer_evidence_ids`, `metadata.selected_cells` and `metadata.calculation` compatible.
- Do not call VLM when validated structured evidence suffices; preserve visual/OCR and caller-provided claim verification paths.
- Do not commit uploaded PDFs, model weights, caches, index, secrets or benchmark outputs. No automatic remote push.

---

### Task 1: Define requirements, source references and validated arithmetic

**Files:** Create `backend/app/reasoning/structured_synthesis.py`; create `backend/tests/test_structured_synthesis.py`.

**Interfaces:** `synthesize(question: str, evidence: list[dict], *, document_id: str | None = None) -> dict | None`. Return `None` for unsupported question type; otherwise `status`, `answer`, `requirements`, `claims`, `facts`, `calculations`, `selected_cells`, `answer_evidence_ids`, `pages`.

- [ ] **Step 1: RED tests** asserting two-page growth computes Decimal 10.231 and ~19.4%, two independently sourced facts, valid calculations, real cell bbox and `None` for absent bbox; assertions for wrong unit, missing operand, ambiguous values, zero baseline and mismatched metric.
- [ ] **Step 2: Verify RED:** `python -m pytest backend/tests/test_structured_synthesis.py -q` must fail because synthesis is missing.
- [ ] **Step 3: Implement:** factor question requirements from existing `GroundedAnswerGenerator._compound_clauses`; use `select_year_cells` to preserve same-table selection, and strict table-row/header matching for cross-page operands. Generate SourceRef directly from each evidence item (`document_id`, `page`, `metadata.cell_bboxes`), calculation results with `Decimal`, and reject mismatched scope/unit/period or ambiguous candidates.
- [ ] **Step 4: GREEN:** rerun targeted suite; test both single-table and multi-table, including legacy-format selected cell and calculation metadata.

### Task 2: Prove multiple claims and integrate safely into QueryPipeline

**Files:** Modify `backend/app/query/pipeline.py`; extend `backend/tests/test_structured_synthesis.py` and `backend/tests/test_query_pipeline.py`.

**Interfaces:** `synthesize` result is used only when all requirements have supported claims. When a structured calculation fails, return unsupported; legacy generator remains for non-structured queries. Caller claims must remain authoritative.

- [ ] **Step 1: RED tests** asserting growth on page A + driver prose on page B yields two source-linked claims; missing or negated driver fails whole synthesis; two separate calculations do not drop a requirement; pipeline respects required external claims and does not call VLM.
- [ ] **Step 2: Verify RED** with targeted pytest cases.
- [ ] **Step 3: Implement:** validate direct prose evidence through explicit relation markers and polarity; integrate synthesis after supplemental retrieval and before refusal, allow it to overcome only structured comparison false negatives, return legacy metadata derived from validated synthesis, and enforce caller claim verification.
- [ ] **Step 4: GREEN:** run `python -m pytest backend/tests/test_query_pipeline.py backend/tests/test_structured_synthesis.py -q` and resolve regression before proceeding.

### Task 3: Display click-through claim / operand provenance

**Files:** Modify `frontend/src/contracts.ts`, `frontend/src/App.tsx` and optionally `frontend/src/style.css` (check exact stylesheet name).

**Interfaces:** optional `Answer.metadata.synthesis`, `SynthesisClaim.source_refs`, `SynthesisFact.source_refs`; clicking source navigates with existing `locate(Evidence)` and uses cell bbox when present.

- [ ] **Step 1: RED** `npm run build` against typed use of new synthesis models, confirm type errors until contracts exist.
- [ ] **Step 2: Implement:** typed optional metadata, claim cards with per-source actions, calculation operand display with source navigation, old answer UI as fallback, no synthetic source coordinates.
- [ ] **Step 3: GREEN:** `npm run build` inside `frontend`.

### Task 4: Verify baseline and commit

**Files:** integration sources and tests touched in Tasks 1–3; no benchmark output staged.

- [ ] **Step 1: Run** `python -m pytest backend/tests -q` and `npm run build` from `frontend`.
- [ ] **Step 2: Run** 16-case `complex-v1` benchmark using the repository benchmark runner; compare failed cases, page recall, abstention accuracy and token F1 with baseline (0, 1.0, 1.0, 0.3892).
- [ ] **Step 3: Review** `git diff --check` and `git status --short`; ensure only relevant files changed and no model/data artifacts are staged.
- [ ] **Step 4: Commit** implementation changes separately from design commit, only if acceptance checks meet spec; never push automatically.
