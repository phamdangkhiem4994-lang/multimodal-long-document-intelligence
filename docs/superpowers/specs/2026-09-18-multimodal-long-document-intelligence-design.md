# Design Spec — Multimodal Long-Document Intelligence

**Ngày:** 2026-09-18
**Trạng thái:** Design approved for specification review
**Tên đề tài:** Nghiên cứu và xây dựng hệ thống truy xuất, định vị và suy luận đa phương thức trên tài liệu dài bằng kiến trúc Hierarchical Multimodal RAG

## 1. Mục tiêu

Xây dựng một hệ thống chạy offline có khả năng nhận một PDF mới hoàn toàn, tự phân tích cấu trúc và nội dung đa phương thức, xây dựng chỉ mục phân cấp, truy xuất bằng nhiều tín hiệu, suy luận trên nhiều trang và nhiều modality, sau đó trả lời kèm bằng chứng có thể định vị lại chính xác trong tài liệu.

Hệ thống tập trung vào long-form complex documents, đặc biệt:

- Báo cáo thường niên, báo cáo tài chính và báo cáo doanh nghiệp.
- Bài báo khoa học, luận văn và tài liệu kỹ thuật.
- PDF có văn bản, bảng, hình, biểu đồ, công thức, chú thích và liên kết thông tin giữa nhiều trang.

Mục tiêu nghiên cứu là đo được giá trị của kiến trúc Hierarchical Multimodal RAG so với RAG văn bản thông thường và các biến thể multimodal đơn giản hơn.

## 2. Ràng buộc triển khai

### Máy phát triển

- Intel Core i5-14400F.
- RAM 40 GB.
- NVIDIA RTX 3060 12 GB.

### Máy báo cáo

- Acer Nitro 5.
- Intel Core i5-12450H.
- RAM 8 GB.
- NVIDIA RTX 3050 4 GB.

Hệ thống phải hỗ trợ chế độ offline và phải có khả năng ingest một PDF mới ngay trên máy báo cáo. Runtime phải quản lý model tuần tự để tránh nhiều model cùng chiếm VRAM.

## 3. Technology Stack

- Python.
- PyTorch.
- Hugging Face Transformers.
- Open-source VLM/LLM.
- PyMuPDF.
- PaddleOCR / PP-StructureV3.
- Document Layout Analysis.
- Text embedding model.
- CLIP.
- ColPali / ColQwen-family visual document retriever.
- Reranker.
- FAISS.
- Qdrant.
- FastAPI.
- React.

Model cụ thể chưa khóa cứng trong design; nhóm sẽ benchmark model phù hợp với RTX 3060 và RTX 3050 4 GB trước khi chốt runtime profile.

## 4. Kiến trúc tổng thể

```text
LONG COMPLEX PDF
        |
        v
Document Preflight
        |
        v
PDF Native Extraction
        |
        +----------------------+
        |                      |
        v                      v
Native Text              Complex / Scan Pages
                               |
                               v
                    OCR + Layout Analysis
                               |
        +----------------------+
        |
        v
Multimodal Element Extraction
        |
        v
Structural Reconstruction
        |
        v
Document IR
        |
        v
Semantic Enrichment
        |
        v
Multimodal Encoding
  +-----------+-----------+
  |           |           |
 Text       Visual      Structure
  |           |           |
  +-----------+-----------+
              |
              v
Hierarchical Index Construction
              |
       Qdrant / FAISS
              |
============== QUERY TIME ==============
              |
              v
            Query
              |
              v
Query Understanding
              |
              v
Query Decomposition
              |
              v
Hierarchical Retrieval
Document -> Section -> Page -> Element
              |
              v
Parallel Hybrid Retrieval
Text + BM25 + Visual + Structural
              |
              v
Candidate Fusion
              |
              v
Cross-modal Reranker
              |
              v
Evidence Expansion
              |
              v
Evidence Graph
              |
              v
Evidence Sufficiency Check
              |
              v
Multi-hop Multimodal Reasoning
              |
              v
Claim-Evidence Verification
              |
              v
Confidence / Grounding
              |
              v
Answer + Page + Bounding Box + Evidence
```

## 5. Document Preflight

Preflight chạy trước mọi bước AI để xác định cách xử lý tài liệu.

Nhiệm vụ:

- Kiểm tra PDF hợp lệ và có thể đọc.
- Tính document hash để phát hiện trùng lặp.
- Đọc metadata.
- Đếm trang và kích thước trang.
- Xác định PDF native, scanned hoặc hybrid.
- Phát hiện ngôn ngữ chính.
- Ghi processing profile.
- Ước lượng những trang cần OCR/layout analysis.

Kết quả preflight được lưu để các bước sau không phải suy đoán lại.

## 6. PDF Parsing và Layout Analysis

### 6.1 Native extraction

PyMuPDF được dùng trước để:

- Đọc text native.
- Đọc metadata.
- Lấy ảnh embedded.
- Lấy tọa độ text block.
- Render page image khi cần.

Hệ thống không OCR toàn bộ PDF theo mặc định.

### 6.2 OCR và layout

PP-StructureV3 / PaddleOCR được dùng có chọn lọc cho:

- Scan pages.
- Complex layout pages.
- Table regions.
- Figures/charts có text.
- Formula regions.
- Reading-order recovery.

Quy trình ưu tiên page-by-page để kiểm soát RAM:

```text
load page
 -> process
 -> persist result
 -> release temporary image/tensor
 -> next page
```

## 7. Multimodal Element Extraction

Mỗi page có thể chứa:

- heading
- paragraph
- list
- table
- figure
- chart
- formula
- caption
- footnote
- reference
- page header/footer

Mỗi element phải giữ:

- element_id
- type
- page_number
- bounding box
- raw content
- normalized content
- section relationship
- caption relationship
- extraction confidence nếu parser cung cấp
- provenance

## 8. Structural Reconstruction

Hệ thống tái dựng ba lớp cấu trúc.

### Physical structure

- Page.
- Bounding box.
- Reading order.
- Layout blocks.

### Logical structure

- Document.
- Section.
- Subsection.
- Heading hierarchy.
- Paragraph sequence.

### Semantic/relational structure

- figure ↔ caption
- table ↔ caption
- element ↔ section
- reference ↔ target
- nearby elements
- cross-page continuation
- same entity
- supports / contradicts nếu được semantic stage suy ra

Các relation nâng cao vẫn được giữ trong scope, nhưng phải có provenance cho cách relation được tạo.

## 9. Document IR

Document IR là format nội bộ chuẩn xuyên suốt project.

```text
Document
├── metadata
├── sections[]
│   ├── section_id
│   ├── title
│   ├── level
│   ├── page_range
│   └── summary
├── pages[]
│   ├── page_number
│   ├── dimensions
│   ├── raw_text
│   └── elements[]
│       ├── text_block
│       ├── table
│       ├── figure
│       ├── chart
│       ├── formula
│       └── caption
└── relations[]
```

Ví dụ element:

```json
{
  "element_id": "p12_table_02",
  "type": "table",
  "page": 12,
  "bbox": [82, 211, 913, 615],
  "section_id": "sec_3_2",
  "content": "...",
  "caption": "Table 4. Experimental results",
  "embedding_ids": {
    "text": "emb_text_183",
    "visual": "emb_visual_91"
  }
}
```

Document IR phải đủ độc lập để parser, indexer, retriever và frontend không phụ thuộc trực tiếp vào implementation của nhau.

## 10. Semantic Enrichment

Sau khi tạo IR, hệ thống bổ sung representation giúp retrieval tốt hơn.

Bao gồm:

- Section summary.
- Page summary.
- Table serialization.
- Table row/column verbalization.
- Figure description.
- Chart description.
- OCR labels trong chart.
- Caption enrichment.
- Keyword/entity metadata.
- Formula text/LaTeX nếu parser hỗ trợ.

Ví dụ table:

```text
Raw:
2024 | 2025
100  | 130

Enriched:
Revenue 2024 = 100
Revenue 2025 = 130
```

Enrichment không thay thế raw evidence. Raw content luôn được giữ để verification và citation.

## 11. Multimodal Encoding

### Text representation

Dùng embedding model cho:

- section title + summary
- paragraph
- page text
- serialized table
- chart/figure descriptions

### Visual representation

Dùng:

- CLIP cho baseline và image-level representation.
- ColPali / ColQwen-family retriever cho page-level visual document retrieval.

Visual representation giữ được layout, bảng, chart và các tín hiệu trực quan mà text-only extraction có thể bỏ sót.

### Structural representation

Metadata/index fields gồm:

- document_id
- section_id
- page_number
- element_type
- bbox
- parent/child relationship
- reference relationship

## 12. Hierarchical Indexing

Hệ thống xây nhiều tầng index:

```text
Document Index
    |
Section Index
    |
Page Index
    |
Element Index
```

Qdrant dùng cho vector + metadata + multivector workloads. FAISS được giữ làm:

- baseline.
- fallback local nhẹ.
- môi trường thực nghiệm.

BM25/lexical index được xây song song để bắt exact terms như:

- Table 6
- EBITDA
- IFRS 16
- ResNet-50
- F1-score
- Algorithm 2

## 13. Query Understanding

Mỗi câu hỏi được phân tích thành:

- normalized query
- language
- query type
- entities/keywords
- expected answer type
- required modalities
- likely document regions

Các query type chính:

- textual
- numeric/table
- visual
- cross-page
- mixed

Query router dùng classification này để điều chỉnh retrieval strategy.

## 14. Query Decomposition

Complex queries được tách thành subqueries khi cần.

Ví dụ:

> Phương pháp đề xuất khác baseline ở đâu và kết quả thực nghiệm có chứng minh cải tiến đó không?

Có thể tách thành:

1. Proposed method khác baseline thế nào?
2. Experimental results của proposed method và baseline là gì?
3. Discussion có giải thích hoặc xác nhận kết quả không?

Mỗi subquery retrieve riêng, sau đó evidence được hợp nhất trước reasoning.

## 15. Hierarchical Multimodal Retrieval

Retrieval chính đi theo coarse-to-fine:

```text
Query
  |
  v
Document / Section Retrieval
  |
  v
Relevant Pages
  |
  v
Relevant Elements
  |
  v
Candidate Evidence
```

Mỗi tầng dùng representation thích hợp.

### Section level

- title
- summary
- text embedding
- lexical matches

### Page level

- page text embedding
- visual page embedding
- section context

### Element level

- paragraph -> text embedding
- table -> serialized + structural representation
- figure -> visual embedding + description
- chart -> visual embedding + OCR + description
- formula -> text/image representation

## 16. Parallel Hybrid Retrieval

Các retriever chạy như các nguồn candidate độc lập:

- Dense text retrieval.
- BM25 lexical retrieval.
- Visual retrieval.
- Structural retrieval.
- Relation-aware retrieval.

Kết quả được đưa vào candidate fusion thay vì giả định một similarity score duy nhất đủ cho mọi query.

## 17. Candidate Fusion và Reranking

Candidate fusion hợp nhất result từ nhiều retriever, loại duplicate và giữ provenance của mỗi candidate.

Reranker chỉ chạy trên top candidate set để giảm chi phí.

Reranking có thể sử dụng:

- Cross-encoder reranker.
- Multimodal reranker.
- Relation/hierarchy features.
- Exact-match features.

Một scoring formulation có thể được nghiên cứu:

```text
score =
    alpha * text_similarity
  + beta  * visual_similarity
  + gamma * hierarchy_score
  + delta * reranker_score
```

nhưng production pipeline không phụ thuộc bắt buộc vào công thức tuyến tính này.

## 18. Evidence Expansion

Retriever có thể tìm đúng một node nhưng chưa đủ ngữ cảnh. Evidence Expansion mở rộng candidate theo relation.

Ví dụ:

```text
Paragraph: "The results are shown in Table 7."
        |
        +-> Table 7
        +-> Table caption
        +-> nearby discussion
        +-> adjacent page if table continues
```

Các expansion rule:

- neighboring paragraphs
- referenced table/figure
- caption
- parent section
- adjacent page
- continuation block
- cited reference target

## 19. Evidence Graph

Evidence được biểu diễn thành graph nhẹ.

Node:

- text evidence
- table evidence
- figure evidence
- chart evidence
- formula evidence

Edge có thể gồm:

- belongs_to_section
- belongs_to_page
- caption_of
- nearby
- references
- same_entity
- supports
- contradicts
- continuation_of

Evidence graph phục vụ cross-page reasoning và giữ quan hệ giữa bằng chứng.

## 20. Evidence Sufficiency Check

Trước khi reasoning cuối cùng, hệ thống kiểm tra:

- Có đủ modality cần thiết chưa?
- Numeric question đã có đủ số liệu chưa?
- Comparison question có evidence cho cả hai phía chưa?
- Visual question đã có image/page evidence chưa?
- Cross-page query đã tìm được các phần cần liên kết chưa?

Nếu chưa đủ, hệ thống có thể:

1. mở rộng evidence;
2. chạy retrieval bổ sung;
3. agentic retrieval quyết định subquery mới;
4. cuối cùng trả về trạng thái insufficient nếu vẫn thiếu.

## 21. Multi-hop Multimodal Reasoning

Reasoner hỗ trợ:

- textual reasoning
- table reasoning
- numeric reasoning
- visual reasoning
- cross-page reasoning
- cross-modal reasoning
- multi-hop reasoning

Ví dụ annual report:

```text
Table -> Revenue 2024
Table/Chart -> Revenue 2025
Management Discussion -> Cause
             |
             v
      Numeric + textual synthesis
```

Ví dụ scientific paper:

```text
Method
  +
Baseline
  +
Experiment Table
  +
Discussion
  |
  v
Cross-page reasoning
```

## 22. Numeric Reasoner

Các phép tính rõ ràng như:

- absolute difference
- percentage increase/decrease
- ratio
- aggregation

được thực hiện bằng deterministic code khi dữ liệu có thể parse thành số, thay vì yêu cầu LLM tự tính.

Kết quả phép tính giữ reference tới source cells.

## 23. Claim–Evidence Verification

Sau answer generation, hệ thống tách các claim và kiểm tra claim-evidence alignment.

Mỗi claim nên giữ:

```json
{
  "claim": "Doanh thu tăng 18.4%",
  "evidence_ids": [
    "p32_table_6_row_3"
  ],
  "verification_status": "supported"
}
```

Verifier có thể đánh dấu:

- supported
- partially_supported
- unsupported
- conflicting

Unsupported claims không được xuất hiện như fact trong final answer.

## 24. Confidence và Grounding

Hệ thống giữ confidence/grounding signal, nhưng phải lưu nguồn tạo score.

Có thể kết hợp:

- retrieval score
- reranker score
- evidence coverage
- verifier result
- modality completeness

Không coi một score chưa calibration là xác suất đúng tuyệt đối.

Output có cả machine-readable signals và user-facing evidence.

## 25. Output Contract

```json
{
  "answer": "...",
  "confidence": 0.84,
  "grounding_status": "supported",
  "reasoning_type": "cross_page_multimodal",
  "pages": [12, 13, 37],
  "evidence": [
    {
      "evidence_id": "p12_table_2",
      "page": 12,
      "bbox": [82, 211, 913, 615],
      "type": "table"
    }
  ],
  "claims": []
}
```

Frontend dùng page + bbox để nhảy đúng vị trí và highlight evidence.

## 26. Agentic Retrieval

Khi evidence sufficiency check thất bại, agentic retrieval có thể quyết định:

- reformulate query
- tạo subquery
- tìm section khác
- mở rộng page range
- yêu cầu visual retrieval
- retrieve referenced table/figure

Agentic retrieval là vòng kiểm soát retrieval, không thay thế deterministic pipeline.

## 27. Multi-document Reasoning

Hệ thống mở rộng để một workspace có thể chứa nhiều PDF.

Pipeline thêm document selection trước section retrieval:

```text
Query
 -> Document Retrieval
 -> Section
 -> Page
 -> Element
 -> Cross-document Evidence Graph
 -> Reasoning
```

Document provenance phải được giữ trong mọi evidence.

## 28. Conversational Memory

Follow-up questions có thể dùng conversation state:

- previous question
- selected documents
- previous evidence ids
- resolved entities
- user references như "bảng đó", "phương pháp này"

Memory chỉ cung cấp context cho query understanding; factual answer vẫn phải grounding vào document evidence.

## 29. Model Runtime / Resource Orchestrator

Đây là subsystem bắt buộc để chạy được trên RTX 3050 4 GB.

```text
OCR/Layout model
   -> release

Embedding model
   -> release

Visual retriever
   -> release/offload

Reranker
   -> release/offload

LLM/VLM reasoner
```

Module:

```text
model_runtime/
├── model_manager
├── gpu_memory_manager
├── device_selector
├── quantization
├── model_cache
└── inference_profiles
```

Các profile:

### Development profile

RTX 3060 12 GB + 40 GB RAM:

- larger batch sizes
- full visual retrieval
- faster indexing
- profiling/evaluation enabled

### Demo profile

RTX 3050 4 GB + 8 GB RAM:

- page-streamed processing
- small batch
- quantized local models
- CPU offload khi cần
- strict model unload
- cache intermediate artifacts

## 30. Persistence

Lưu:

- original PDF
- document metadata
- page images cần thiết
- Document IR
- semantic enrichment
- embeddings
- Qdrant collections / FAISS indexes
- evidence graph
- processing status
- model/config version
- experiment metadata

Document hash dùng để tái sử dụng index nếu cùng tài liệu được upload lại.

## 31. Cache

Cache có thể gồm:

- parsed page
- OCR result
- layout result
- enrichment result
- embeddings
- retrieval result
- VLM description
- reasoning intermediate artifacts trong debug mode

Cache phải version theo model/config để tránh dùng artifact cũ không tương thích.

## 32. Backend Modules

```text
backend/
├── ingestion/
│   ├── preflight
│   ├── pdf_reader
│   ├── ocr
│   ├── layout_analysis
│   ├── element_extraction
│   └── structure_builder
├── document_ir/
│   ├── models
│   ├── relations
│   ├── enrichment
│   └── persistence
├── indexing/
│   ├── text_embedding
│   ├── visual_embedding
│   ├── lexical_index
│   ├── qdrant
│   └── faiss_baseline
├── retrieval/
│   ├── query_understanding
│   ├── query_decomposition
│   ├── query_router
│   ├── document_retriever
│   ├── section_retriever
│   ├── page_retriever
│   ├── element_retriever
│   ├── visual_retriever
│   ├── lexical_retriever
│   ├── fusion
│   ├── evidence_expansion
│   └── reranker
├── reasoning/
│   ├── evidence_builder
│   ├── evidence_graph
│   ├── sufficiency
│   ├── numeric_reasoner
│   ├── multimodal_reasoner
│   ├── verifier
│   └── confidence
├── agentic/
│   └── retrieval_controller
├── runtime/
│   ├── model_manager
│   ├── gpu_memory_manager
│   ├── device_selector
│   └── profiles
├── evaluation/
│   ├── retrieval_eval
│   ├── answer_eval
│   ├── citation_eval
│   ├── ablation
│   └── performance
└── api/
```

## 33. Frontend

React UI gồm:

- Upload Document.
- Processing Progress.
- Document Library.
- PDF Viewer.
- Chat.
- Evidence Panel.
- Citation click-to-highlight.
- Multi-document selection.
- Evaluation / Debug View.

Progress UI phải phản ánh trạng thái thật:

```text
Parsing document ............ done
Detecting structure ......... done
Extracting tables ........... done
Extracting figures .......... done
Building hierarchy .......... done
Creating embeddings ......... done
Building index .............. done
Document ready
```

## 34. Core Interfaces

Bốn interface phải được khóa sớm để 5 thành viên làm song song.

### DocumentIR

Đại diện chuẩn cho tài liệu, page, element và relation.

### Retriever

```python
retrieve(query, document_scope, options) -> RetrievalResult
```

### Evidence

```text
evidence_id
document_id
page
bbox
type
content
relations
scores
provenance
```

### Answer

```text
answer
claims
evidence
pages
reasoning_type
confidence
grounding_status
```

## 35. FastAPI Boundary

Các API tối thiểu:

- POST /documents
- GET /documents/{id}/status
- GET /documents/{id}
- GET /documents/{id}/pages/{page}
- POST /query
- GET /query/{id}/evidence
- GET /health
- GET /runtime/status

Có thể bổ sung endpoint evaluation/debug trong development profile.

## 36. Error Handling và Recovery

Các failure case cần xử lý:

- corrupted PDF
- encrypted PDF
- OCR failure
- layout model failure
- table extraction failure
- out-of-memory GPU
- out-of-memory RAM
- vector index unavailable
- model loading failure
- evidence insufficient
- timeout/cancel indexing

Mỗi stage ghi processing state để có thể resume hoặc retry thay vì ingest lại toàn tài liệu.

Fallback ví dụ:

- visual retriever lỗi -> text/BM25 retrieval vẫn hoạt động.
- Qdrant không chạy -> FAISS fallback.
- VLM unavailable -> text/table reasoning mode.
- GPU OOM -> unload + smaller batch + CPU/offload profile.

## 37. Evaluation Architecture

Evaluation là module chính thức của project.

### Baselines

#### Baseline A

Text RAG + FAISS.

#### Baseline B

Text + CLIP multimodal retrieval.

#### Baseline C

Text + visual document retrieval.

#### Proposed

Hierarchical Multimodal RAG:

- hierarchical retrieval
- text retrieval
- lexical retrieval
- ColPali/ColQwen visual retrieval
- structural signals
- reranker
- query decomposition
- evidence expansion
- evidence graph
- cross-page multimodal reasoning
- verification

### Retrieval metrics

- Recall@K.
- MRR.
- nDCG.
- page localization accuracy.
- element localization accuracy.

### Answer metrics

Tùy benchmark/dataset:

- Exact Match.
- F1.
- numerical accuracy.
- semantic answer score.

### Grounding metrics

- citation precision.
- citation recall.
- claim support rate.
- page evidence accuracy.

### Performance metrics

- ingest time.
- query latency.
- RAM peak.
- VRAM peak.
- index size.

## 38. Ablation Study

Full system được so với các biến thể loại từng thành phần:

- without hierarchy
- without visual retrieval
- without BM25
- without reranker
- without query decomposition
- without evidence expansion
- without evidence graph
- without verification

Ablation giúp xác định thành phần nào thực sự đóng góp vào chất lượng.

## 39. Dataset / Test Documents

Thực nghiệm chính ưu tiên:

1. Annual / financial / corporate reports.
2. Scientific papers / technical documents.

Luận văn và long technical PDFs vẫn thuộc input scope.

Test set cần chứa câu hỏi:

- single-page textual
- table/numeric
- visual
- cross-page
- mixed modality
- multi-hop
- insufficient-evidence

## 40. Testing Strategy

### Unit tests

- Document IR serialization.
- relation construction.
- table serialization.
- numeric calculations.
- candidate fusion.
- evidence graph operations.
- answer schema.

### Integration tests

- new PDF -> IR.
- IR -> indexes.
- query -> evidence.
- evidence -> answer.
- answer citation -> PDF bbox.

### Regression tests

Một bộ PDF cố định dùng để phát hiện retrieval/answer quality giảm sau khi thay model/config.

### Hardware validation

Cùng một flow được benchmark trên:

- RTX 3060 development machine.
- Acer Nitro 5 RTX 3050 4 GB / 8 GB RAM.

## 41. Team Split — 5 thành viên

### Thành viên 1

Document ingestion:

- preflight
- PyMuPDF
- OCR
- layout
- Document IR
- structural reconstruction

### Thành viên 2

Text retrieval:

- semantic enrichment
- text embedding
- BM25
- FAISS/Qdrant
- document/section retrieval

### Thành viên 3

Multimodal retrieval:

- CLIP
- ColPali/ColQwen
- page/element retrieval
- fusion
- reranker

### Thành viên 4

Reasoning:

- query decomposition
- evidence expansion
- evidence graph
- numeric reasoning
- multimodal reasoning
- verification/confidence
- agentic retrieval

### Thành viên 5

Application/integration:

- FastAPI
- React
- PDF viewer
- citation highlight
- runtime status
- multi-document UI
- integration

Evaluation được cả nhóm đóng góp theo module mình phụ trách, sau đó tích hợp thành một evaluation pipeline chung.

## 42. Timeline — 8 tuần

### Tuần 1–2

- Project foundation.
- Document IR.
- PDF ingest.
- OCR/layout.
- baseline text retrieval.
- API skeleton.

### Tuần 3–4

- hierarchy reconstruction.
- semantic enrichment.
- Qdrant/FAISS.
- BM25.
- visual retrieval.
- reranker.

### Tuần 5–6

- query decomposition.
- evidence expansion.
- evidence graph.
- multimodal reasoning.
- verifier.
- React/PDF viewer integration.
- agentic retrieval prototype.
- multi-document support.

### Tuần 7–8

- evaluation.
- ablation.
- performance benchmark.
- optimize laptop profile.
- failure recovery.
- demo hardening.
- report figures/tables/results.

## 43. Definition of Done

Một bản demo đạt yêu cầu khi có thể:

```text
PDF mới chưa từng index
 -> upload
 -> preflight
 -> parse/OCR/layout
 -> tạo Document IR
 -> semantic enrichment
 -> tạo text + visual + lexical indexes
 -> query understanding/decomposition
 -> hierarchical multimodal retrieval
 -> rerank
 -> evidence expansion/graph
 -> reasoning
 -> verification
 -> trả lời
 -> chỉ đúng document/page/table/figure/text region
```

và chạy offline trên máy báo cáo với runtime profile phù hợp.

Project chỉ được xem là hoàn tất về mặt nghiên cứu khi ngoài demo còn có:

- baseline comparison.
- retrieval metrics.
- answer/grounding metrics.
- ablation results.
- RAM/VRAM/latency measurements.
- documented limitations.

## 44. Các quyết định đã khóa

- Input chính là long-form complex PDF.
- Hệ thống phải ingest được PDF mới.
- Offline operation là yêu cầu chính.
- Document IR là contract trung tâm.
- Retrieval là hierarchical và multimodal.
- Text, lexical, visual và structural retrieval đều được giữ.
- CLIP, ColPali/ColQwen, FAISS, Qdrant và reranker đều nằm trong scope.
- Evidence Graph, confidence/grounding và verifier đều nằm trong scope.
- Query decomposition, evidence expansion và agentic retrieval đều nằm trong scope.
- Multi-document reasoning và conversational follow-up nằm trong scope mở rộng của cùng kiến trúc.
- React + FastAPI là application stack.
- Evaluation và ablation được xây như subsystem chính thức.

## 45. Quyết định sẽ benchmark trước khi khóa implementation

Các lựa chọn dưới đây chưa nên cố định bằng suy đoán:

- text embedding model cụ thể.
- ColPali vs ColQwen variant cụ thể.
- VLM/LLM reasoning model.
- reranker model.
- quantization format.
- Qdrant vs FAISS usage ratio trên demo laptop.
- OCR/layout lightweight profile.
- batching/resolution limits.

Các quyết định này phải dựa trên benchmark chất lượng + RAM + VRAM + latency trên hai cấu hình phần cứng mục tiêu.
