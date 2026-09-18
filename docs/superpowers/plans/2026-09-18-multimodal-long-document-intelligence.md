# Multimodal Long-Document Intelligence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an offline end-to-end Hierarchical Multimodal RAG system that can ingest a new long complex PDF, build multimodal indexes, answer cross-page questions, and return grounded evidence with page/bounding-box citations.

**Architecture:** Python/FastAPI backend centered on a typed Document IR; PyMuPDF + optional PaddleOCR/PP-StructureV3 adapters for ingestion; dense, lexical, visual, structural and relation-aware retrieval fused into hierarchical retrieval; evidence graph + multimodal reasoning + verification; React frontend with PDF evidence highlighting; configurable runtime profiles for RTX 3060 development and RTX 3050 4GB demo environments.

**Tech Stack:** Python 3.11+, PyTorch, Transformers, PyMuPDF, optional PaddleOCR, sentence-transformers-compatible embeddings, CLIP/ColPali/ColQwen adapters, FAISS/Qdrant adapters, FastAPI, React + TypeScript + Vite, pytest.

**Spec:** `docs/superpowers/specs/2026-09-18-multimodal-long-document-intelligence-design.md`

## Global Constraints

- Input scope is long-form complex PDF.
- A new unseen PDF must be ingestible offline.
- Document IR is the central contract.
- Retrieval remains hierarchical and multimodal.
- Text, lexical, visual and structural retrieval are all in scope.
- CLIP, ColPali/ColQwen, FAISS, Qdrant and reranking remain in scope.
- Evidence Graph, confidence/grounding and verification remain in scope.
- Query decomposition, evidence expansion and agentic retrieval remain in scope.
- Multi-document reasoning and conversational follow-up remain in scope.
- React + FastAPI is the application stack.
- Evaluation and ablation are first-class subsystems.
- Demo profile must support Acer Nitro 5, i5-12450H, 8 GB RAM, RTX 3050 4 GB through streaming, quantization/offload adapters, small batches and strict model lifecycle control.
- Heavy ML integrations must degrade to deterministic/lightweight local fallbacks so development and tests do not require model downloads or external services.
- Every production behavior is introduced test-first.

---

### Task 1: Repository foundation and core contracts

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `README.md`
- Create: `backend/app/__init__.py`
- Create: `backend/app/config.py`
- Create: `backend/app/models/document.py`
- Create: `backend/app/models/retrieval.py`
- Create: `backend/app/models/answer.py`
- Create: `backend/tests/test_models.py`

**Interfaces:**
- Produces: `DocumentIR`, `DocumentPage`, `DocumentElement`, `DocumentSection`, `DocumentRelation`, `BoundingBox`, `RetrievalResult`, `Evidence`, `Answer`, `Claim`, `Settings`.

- [ ] **Step 1: Write failing model serialization tests**

```python
def test_document_ir_round_trips_json():
    doc = DocumentIR(document_id="doc-1", title="Demo", page_count=1)
    restored = DocumentIR.model_validate_json(doc.model_dump_json())
    assert restored == doc

def test_answer_keeps_bbox_grounding():
    answer = Answer(
        answer="42",
        grounding_status="supported",
        reasoning_type="numeric",
        pages=[3],
        evidence=[Evidence(
            evidence_id="e1", document_id="d1", page=3,
            bbox=BoundingBox(x0=1, y0=2, x1=3, y1=4),
            type="table", content="42", provenance=["parser"]
        )],
    )
    assert answer.evidence[0].bbox.x1 == 3
```

- [ ] **Step 2: Run tests and confirm missing modules fail**

Run: `pytest backend/tests/test_models.py -q`  
Expected: import/module failures for the not-yet-created app contracts.

- [ ] **Step 3: Implement typed Pydantic contracts and Settings**

Use discriminated but extensible string fields for element/relation/query types; include model/config version fields and provenance.

- [ ] **Step 4: Run tests**

Run: `pytest backend/tests/test_models.py -q`  
Expected: PASS.

- [ ] **Step 5: Commit**

`git commit -am "feat: add core document and answer contracts"`

### Task 2: Persistence, document workspace and preflight

**Files:**
- Create: `backend/app/storage/workspace.py`
- Create: `backend/app/ingestion/preflight.py`
- Create: `backend/tests/test_preflight.py`
- Create: `backend/tests/test_workspace.py`

**Interfaces:**
- Consumes: `DocumentIR`.
- Produces: `DocumentWorkspace`, `PreflightReport`, `preflight_pdf(path)`.

- [ ] **Step 1: Write failing tests**

```python
def test_workspace_persists_ir(tmp_path):
    ws = DocumentWorkspace(tmp_path)
    ws.save_ir(DocumentIR(document_id="d1", title="x", page_count=0))
    assert ws.load_ir("d1").title == "x"

def test_preflight_detects_native_pdf(sample_native_pdf):
    report = preflight_pdf(sample_native_pdf)
    assert report.page_count == 1
    assert report.document_kind in {"native", "hybrid"}
    assert len(report.sha256) == 64
```

- [ ] **Step 2: Verify RED**

Run: `pytest backend/tests/test_preflight.py backend/tests/test_workspace.py -q`.

- [ ] **Step 3: Implement workspace layout and PyMuPDF preflight**

Persist under `data/documents/<document_id>/{source.pdf,ir.json,pages/,indexes/,cache/,status.json}`. Preflight computes SHA-256, metadata, page count, text coverage and native/scanned/hybrid classification.

- [ ] **Step 4: Verify GREEN**

Run the two test files.

- [ ] **Step 5: Commit**

`git commit -am "feat: add document workspace and pdf preflight"`

### Task 3: Native parsing, OCR/layout adapters and structural reconstruction

**Files:**
- Create: `backend/app/ingestion/pdf_reader.py`
- Create: `backend/app/ingestion/ocr.py`
- Create: `backend/app/ingestion/layout.py`
- Create: `backend/app/ingestion/structure.py`
- Create: `backend/app/ingestion/pipeline.py`
- Create: `backend/tests/test_ingestion.py`

**Interfaces:**
- Produces: `PDFReader.read_page()`, `OCRProvider.extract()`, `LayoutProvider.analyze()`, `StructureBuilder.build()`, `IngestionPipeline.ingest(path)`.

- [ ] **Step 1: Write failing ingestion test**

```python
def test_ingestion_builds_page_elements_and_sections(sample_heading_pdf, tmp_path):
    pipeline = IngestionPipeline(workspace=DocumentWorkspace(tmp_path))
    ir = pipeline.ingest(sample_heading_pdf)
    assert ir.page_count == 2
    assert any(e.type == "text" for p in ir.pages for e in p.elements)
    assert ir.sections
    assert all(e.bbox is not None for p in ir.pages for e in p.elements)
```

- [ ] **Step 2: Verify RED**

Run: `pytest backend/tests/test_ingestion.py -q`.

- [ ] **Step 3: Implement streaming page extraction**

Use PyMuPDF text blocks with coordinates. OCR/Layout are provider protocols with `NoopOCRProvider` and `HeuristicLayoutProvider` default fallbacks plus optional Paddle adapters loaded lazily.

- [ ] **Step 4: Implement structural reconstruction**

Detect heading candidates by font size/style and numbering patterns; build section hierarchy and caption relations; mark cross-page continuation candidates.

- [ ] **Step 5: Verify GREEN and commit**

Run ingestion tests and commit.

### Task 4: Semantic enrichment and table/figure representations

**Files:**
- Create: `backend/app/enrichment/enricher.py`
- Create: `backend/app/enrichment/tables.py`
- Create: `backend/app/enrichment/figures.py`
- Create: `backend/tests/test_enrichment.py`

**Interfaces:**
- Produces: `DocumentEnricher.enrich(ir)`, `serialize_table()`, `describe_figure()`.

- [ ] **Step 1: Write failing enrichment tests**

Test that a parsed table becomes a searchable verbalized representation and that section/page summaries are deterministic when no LLM provider is configured.

- [ ] **Step 2: Verify RED**

Run: `pytest backend/tests/test_enrichment.py -q`.

- [ ] **Step 3: Implement deterministic enrichment + optional VLM hook**

Fallback summaries use heading + top sentences; figure/chart descriptions use caption/OCR text; optional provider may replace these with VLM descriptions.

- [ ] **Step 4: Verify GREEN and commit**

### Task 5: Runtime model manager and hardware profiles

**Files:**
- Create: `backend/app/runtime/profiles.py`
- Create: `backend/app/runtime/model_manager.py`
- Create: `backend/app/runtime/device.py`
- Create: `backend/tests/test_runtime.py`

**Interfaces:**
- Produces: `RuntimeProfile`, `ModelManager.acquire(name, loader)`, `ModelManager.release(name)`, `DeviceSelector`.

- [ ] **Step 1: Write failing tests**

Verify models are lazily loaded, released, LRU-evicted under a configured budget, and demo profile uses batch size 1 with CPU offload enabled.

- [ ] **Step 2: Verify RED**

- [ ] **Step 3: Implement manager without importing torch at module import time**

GPU detection is lazy. ModelManager works with arbitrary objects in tests and calls `close`, `to("cpu")`, and CUDA cache cleanup only when available.

- [ ] **Step 4: Verify GREEN and commit**

### Task 6: Text, lexical, visual embeddings and vector stores

**Files:**
- Create: `backend/app/indexing/text_embeddings.py`
- Create: `backend/app/indexing/lexical.py`
- Create: `backend/app/indexing/visual.py`
- Create: `backend/app/indexing/vector_store.py`
- Create: `backend/app/indexing/indexer.py`
- Create: `backend/tests/test_indexing.py`

**Interfaces:**
- Produces: `TextEmbedder`, `HashingTextEmbedder`, `BM25Index`, `VisualEmbedder`, `LocalVisualEmbedder`, `VectorStore`, `NumpyVectorStore`, optional `FaissVectorStore`, optional `QdrantVectorStore`, `DocumentIndexer.index(ir)`.

- [ ] **Step 1: Write failing tests**

Verify stable local embeddings, BM25 exact-term behavior, vector metadata filtering and page/section/element index creation.

- [ ] **Step 2: Verify RED**

- [ ] **Step 3: Implement fallbacks**

Hashing text embeddings and compact image histogram/projection visual embeddings make the full pipeline functional offline without downloads. Adapters expose SentenceTransformer/CLIP/ColPali/ColQwen, FAISS and Qdrant integration when packages/models are available.

- [ ] **Step 4: Verify GREEN and commit**

### Task 7: Query understanding, decomposition and conversational memory

**Files:**
- Create: `backend/app/retrieval/query.py`
- Create: `backend/app/retrieval/memory.py`
- Create: `backend/tests/test_query.py`

**Interfaces:**
- Produces: `QueryAnalyzer.analyze()`, `QueryDecomposer.decompose()`, `ConversationMemory.resolve()`.

- [ ] **Step 1: Write failing tests**

Test classification of numeric/table, visual, cross-page and mixed queries; decomposition of compare-and-evidence questions; resolution of follow-up references such as "bảng đó".

- [ ] **Step 2: Verify RED**

- [ ] **Step 3: Implement deterministic Vietnamese/English heuristics with optional LLM provider**

- [ ] **Step 4: Verify GREEN and commit**

### Task 8: Hierarchical hybrid retrieval, fusion and reranking

**Files:**
- Create: `backend/app/retrieval/hierarchical.py`
- Create: `backend/app/retrieval/fusion.py`
- Create: `backend/app/retrieval/reranker.py`
- Create: `backend/tests/test_retrieval.py`

**Interfaces:**
- Produces: `HierarchicalRetriever.retrieve(query, document_scope, options)`, `reciprocal_rank_fusion()`, `Reranker.rerank()`.

- [ ] **Step 1: Write failing retrieval test**

Build a synthetic IR where the query needs a table in one page and explanation in another; assert section → page → element narrowing and provenance from text/BM25/visual/structural sources.

- [ ] **Step 2: Verify RED**

- [ ] **Step 3: Implement document/section/page/element retrieval**

Use top-k per stage, metadata filters, subquery aggregation and query-type modality weights.

- [ ] **Step 4: Implement RRF candidate fusion and lexical-overlap fallback reranker**

Optional cross-encoder/multimodal reranker adapter is lazy.

- [ ] **Step 5: Verify GREEN and commit**

### Task 9: Evidence expansion, graph and sufficiency

**Files:**
- Create: `backend/app/reasoning/evidence.py`
- Create: `backend/app/reasoning/graph.py`
- Create: `backend/app/reasoning/sufficiency.py`
- Create: `backend/tests/test_evidence.py`

**Interfaces:**
- Produces: `EvidenceBuilder.expand()`, `EvidenceGraph`, `SufficiencyChecker.check()`.

- [ ] **Step 1: Write failing tests**

Verify "shown in Table 7" expands to the table/caption/nearby discussion, graph edges preserve relation provenance, and numeric comparisons are insufficient until both comparison values are present.

- [ ] **Step 2: Verify RED**

- [ ] **Step 3: Implement relation-aware expansion and lightweight graph traversal**

- [ ] **Step 4: Verify GREEN and commit**

### Task 10: Numeric, multimodal and cross-page reasoning

**Files:**
- Create: `backend/app/reasoning/numeric.py`
- Create: `backend/app/reasoning/reasoner.py`
- Create: `backend/tests/test_reasoning.py`

**Interfaces:**
- Produces: `NumericReasoner`, `Reasoner.answer(query, evidence, context)`.

- [ ] **Step 1: Write failing tests**

Verify deterministic percentage calculations retain source evidence IDs; fallback reasoner synthesizes multiple evidence blocks and cites pages; optional LLM/VLM provider receives only selected evidence.

- [ ] **Step 2: Verify RED**

- [ ] **Step 3: Implement deterministic calculations + extractive grounded fallback**

Provider protocol supports local Transformers/GGUF-compatible implementation later without coupling core logic.

- [ ] **Step 4: Verify GREEN and commit**

### Task 11: Claim verification, confidence and agentic retrieval

**Files:**
- Create: `backend/app/reasoning/verifier.py`
- Create: `backend/app/reasoning/confidence.py`
- Create: `backend/app/agentic/controller.py`
- Create: `backend/tests/test_verification.py`
- Create: `backend/tests/test_agentic.py`

**Interfaces:**
- Produces: `ClaimVerifier.verify()`, `GroundingScorer.score()`, `RetrievalController.run()`.

- [ ] **Step 1: Write failing tests**

Verify unsupported claims are flagged, confidence contains component provenance, and insufficient evidence triggers at most a configurable number of reformulated retrieval rounds.

- [ ] **Step 2: Verify RED**

- [ ] **Step 3: Implement verifier and bounded retrieval controller**

- [ ] **Step 4: Verify GREEN and commit**

### Task 12: End-to-end application service and multi-document support

**Files:**
- Create: `backend/app/services/documents.py`
- Create: `backend/app/services/qa.py`
- Create: `backend/tests/test_service_e2e.py`

**Interfaces:**
- Produces: `DocumentService.ingest()`, `QAService.ask()`.

- [ ] **Step 1: Write failing E2E service test**

Create two PDFs, ingest both, ask a question scoped to both, assert correct document/page evidence and grounded answer contract.

- [ ] **Step 2: Verify RED**

- [ ] **Step 3: Wire ingestion → enrichment → indexing → retrieval → evidence → reasoning → verification**

- [ ] **Step 4: Verify GREEN and commit**

### Task 13: FastAPI API and progress/status

**Files:**
- Create: `backend/app/main.py`
- Create: `backend/app/api/documents.py`
- Create: `backend/app/api/query.py`
- Create: `backend/app/api/runtime.py`
- Create: `backend/tests/test_api.py`

**Interfaces:**
- Produces endpoints from spec: `POST /documents`, `GET /documents/{id}/status`, `GET /documents/{id}`, `GET /documents/{id}/pages/{page}`, `POST /query`, `GET /query/{id}/evidence`, `GET /health`, `GET /runtime/status`.

- [ ] **Step 1: Write failing TestClient tests**

Test upload, status, query, evidence, health and runtime status.

- [ ] **Step 2: Verify RED**

- [ ] **Step 3: Implement routers and dependency container**

Processing status tracks actual named ingestion stages and stores failures/retryable state.

- [ ] **Step 4: Verify GREEN and commit**

### Task 14: React frontend with upload, chat, PDF viewer and evidence highlight

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/vite.config.ts`
- Create: `frontend/tsconfig.json`
- Create: `frontend/src/main.tsx`
- Create: `frontend/src/App.tsx`
- Create: `frontend/src/api.ts`
- Create: `frontend/src/types.ts`
- Create: `frontend/src/components/DocumentUpload.tsx`
- Create: `frontend/src/components/ProcessingProgress.tsx`
- Create: `frontend/src/components/DocumentLibrary.tsx`
- Create: `frontend/src/components/PdfViewer.tsx`
- Create: `frontend/src/components/ChatPanel.tsx`
- Create: `frontend/src/components/EvidencePanel.tsx`
- Create: `frontend/src/components/DebugPanel.tsx`
- Create: `frontend/src/App.test.tsx`

**Interfaces:**
- Consumes: FastAPI contract.
- Produces: browser application for upload/index/query and evidence navigation.

- [ ] **Step 1: Write failing UI test**

Render app against a mock API and assert upload → processing → chat → click evidence updates selected page/bbox.

- [ ] **Step 2: Verify RED**

Run: `npm test -- --run`.

- [ ] **Step 3: Implement typed UI**

Use native PDF iframe/object rendering plus overlay metadata panel initially; API exposes rendered page PNG for precise highlight mode.

- [ ] **Step 4: Verify tests and production build**

Run: `npm test -- --run && npm run build`.

- [ ] **Step 5: Commit**

### Task 15: Evaluation, ablation, sample data, CLI and full verification

**Files:**
- Create: `backend/app/evaluation/metrics.py`
- Create: `backend/app/evaluation/runner.py`
- Create: `backend/app/cli.py`
- Create: `backend/tests/test_evaluation.py`
- Create: `scripts/run_demo.ps1`
- Create: `scripts/run_eval.ps1`
- Modify: `README.md`

**Interfaces:**
- Produces: retrieval metrics, grounding/citation metrics, performance stats and ablation runner.

- [ ] **Step 1: Write failing metric tests**

Validate Recall@K, MRR, nDCG, citation precision/recall and latency aggregation on fixed examples.

- [ ] **Step 2: Verify RED**

- [ ] **Step 3: Implement evaluation runner**

Configurations:
- text RAG + FAISS/local vector fallback
- text + CLIP
- text + visual document retrieval
- full hierarchical multimodal RAG
- ablations without hierarchy, visual, BM25, reranker, decomposition, expansion, graph, verification

- [ ] **Step 4: Implement CLI/demo scripts and documentation**

Commands cover ingest, query, serve, evaluate and runtime diagnostics.

- [ ] **Step 5: Run backend full suite**

`pytest backend/tests -q`.

- [ ] **Step 6: Run frontend tests/build**

`cd frontend; npm test -- --run; npm run build`.

- [ ] **Step 7: Run smoke E2E with generated PDF**

Generate an annual-report-like PDF containing text + table + cross-page explanation, ingest, query and verify page/bbox evidence.

- [ ] **Step 8: Run static checks**

`python -m compileall backend/app` and `git diff --check`.

- [ ] **Step 9: Record hardware/runtime diagnostic output**

Run CLI runtime status so demo-profile behavior is explicit even if the current machine differs from final Acer Nitro 5.

- [ ] **Step 10: Commit**

`git commit -am "feat: complete offline multimodal long-document intelligence system"`

