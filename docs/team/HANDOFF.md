# Bàn giao sườn — nhóm 5 người

Mục tiêu: Hierarchical Multimodal RAG offline trên long-form complex PDF, gồm
báo cáo doanh nghiệp, paper, luận văn và tài liệu kỹ thuật. Đây là sườn tích hợp,
chưa phải hệ thống nghiên cứu hoàn chỉnh.

## Chạy bản chung

Python >= 3.11, Node.js >= 22.12. Mở hai terminal tại thư mục repo:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[api,dev]"
python -m uvicorn app.api.main:app --app-dir backend
```

Terminal thứ hai:

```powershell
cd frontend
npm ci
npm run dev
```

Mở địa chỉ Vite in trong terminal (thường http://127.0.0.1:5173).
Frontend proxy `/api` tới backend :8000. Assets được đóng gói local, không có
CDN. Cần mạng ở bước cài dependencies và chuẩn bị model; runtime không dùng mạng.

Tạo PDF mẫu bằng `python scripts/create_sample_pdf.py`, rồi upload
`data/samples/team-demo.pdf`. Hỏi `Revenue 2025`, bấm bằng chứng để thấy highlight.
Mẫu dùng tiếng Anh để không phụ thuộc font tiếng Việt trên máy mới.

## Phân công và quyền sở hữu module

| Người | Thư mục chính | Input → output | Nghiệm thu trước khi tích hợp |
|---|---|---|---|
| 1 | `backend/app/ingestion`, `storage` | PDF → DocumentIR | Native/scan/hybrid, bảng/hình/caption, tọa độ, lỗi trang, hierarchy |
| 2 | `backend/app/indexing` | IR + text → index + candidates | Embedding thật offline, BM25 đúng, FAISS/Qdrant, reload và model-version |
| 3 | `backend/app/retrieval` | Query + indexes → ranked evidence | CLIP/visual model, fusion, reranker, giữ provenance và ablation |
| 4 | `backend/app/reasoning`, `evidence`, `verification`, `query` | Evidence → Answer | Decomposition, tính số, đủ bằng chứng, VLM, verifier và claims |
| 5 (người tích hợp) | `backend/app/api`, `frontend` | Upload/query → giao diện | Error/status thật, library, PDF viewer, citation, chạy cả hai máy |

Người 2 và 3 thống nhất adapter visual/vector trước khi sửa `indexing`.
Thư mục `models`, `contracts.py`, `config.py`, `pyproject.toml` và contract API
là phần chung: đề xuất thay đổi qua PR, người tích hợp review để tránh phá module.

## Contract v1

Nguồn chuẩn: `backend/app/models/` và `backend/app/contracts.py`.

- **DocumentIR**: `document_id`, `title`, `page_count`, `source_path`, `sha256`,
  `pages`, `sections`, `relations`, `metadata`. Page chứa elements; bản dict
  hiện còn `elements` ở root để tương thích indexer. ID phải ổn định trong tài liệu.
- **Element**: `element_id`, `type`, `page`, `bbox`, `content`, `section_id`,
  `caption`, `provenance`, `metadata`, và `related_evidence_ids` khi có relation.
- **Retriever**: `search(query, top_k, document_id)` → batch có `evidence`,
  `query`, `metadata`; `expand(evidence)` → bằng chứng liên quan. Candidate
  model riêng ở `models/retrieval.py` không phải batch kết quả.
- **Evidence**: `evidence_id`, `document_id`, `page`, `bbox`, `type`, `content`,
  `section_id`, `score`, `provenance`, `metadata`. Giữ raw evidence, không ghi
  mô tả VLM đè lên raw text/table. Lưu enrichment riêng trong metadata.
- **Answer**: `answer`, `grounding_status`, `pages`, `evidence`, `claims`,
  `reasoning_type`, `confidence`, `confidence_components`, `metadata`.
  Confidence mặc định 0 là chưa calibration; UI không hiển thị như xác suất đúng.

Số trang bắt đầu từ **1**; bbox `{x0,y0,x1,y1}` dùng PDF points, gốc ở góc
trên trái, cùng hệ tọa độ với page.width/height. OCR pixels phải quy đổi trước
khi trả IR. Ghi provenance cho mọi quy tắc/model tạo nội dung hay quan hệ.

## API tích hợp

| Endpoint | Mục đích |
|---|---|
| `POST /documents` (multipart `file`) | Upload + ingest + index, trả document_id/status/warnings |
| `GET /documents` | Thư viện tài liệu đã index |
| `GET /documents/{id}` | IR đã index |
| `GET /documents/{id}/status` | ready/partial |
| `GET /documents/{id}/pages/{n}` | Metadata + elements trang |
| `GET /documents/{id}/pages/{n}/image` | PNG phục vụ viewer/highlight |
| `GET /documents/{id}/file` | PDF gốc |
| `GET /documents/{id}/pdf-data` | Dữ liệu binary cho PDF.js, không mở trình PDF mặc định của browser |
| `POST /query` | question + document_id tùy chọn + top_k (1–50) → Answer |
| `POST /ingest` | đường dẫn PDF local → DocumentIR |
| `POST /ingest-and-index` | đường dẫn local → index |
| `GET /runtime/status` | Provider thực tế, contract version, số tài liệu |
| `POST /document-jobs` (multipart `file`) | Trả 202 và job_id; xử lý nền trong tiến trình backend |
| `GET /document-jobs/{id}` | queued/parsing/indexing/ready/partial/failed và kết quả/lỗi |
| `GET /documents/{id}/history` | Lịch sử hỏi đáp và bằng chứng đã lưu |
| `POST /documents/{id}/archive` | Ẩn khỏi thư viện hoạt động, giữ dữ liệu |
| `POST /documents/{id}/restore` | Khôi phục vào thư viện |

Xem `/docs` hoặc `/openapi.json` của backend để biết schema.
Lỗi: 400 PDF không hợp lệ, 404 tài liệu/trang/source không có, 422 input sai.
OCR lỗi riêng trang trả `partial`, không âm thầm coi tài liệu là hoàn chỉnh.
`POST /documents` vẫn chạy đồng bộ để tương thích; giao diện dùng `/document-jobs`
và polling trạng thái thật. Chưa có phần trăm tiến trình từng trang.
Lịch sử hỏi đáp, trạng thái job và lưu trữ được lưu tại
`MLDI_DATA_DIR/application.sqlite`. Job xử lý tuần tự để giới hạn RAM, chỉ hỗ trợ
một tiến trình backend. Khi backend restart, job đang dở chuyển thành failed;
cần upload lại, chưa có cơ chế resume OCR từng trang.

## Git và làm song song

Mỗi người clone repo private bằng tài khoản được chủ repo mời; chưa có lời mời
tự động cho bốn thành viên. Không làm chung một checkout/worktree.

```powershell
git clone https://github.com/phamdangkhiem4994-lang/multimodal-long-document-intelligence.git
cd multimodal-long-document-intelligence
git switch -c team/ingestion
```

Tên nhánh gợi ý: `team/ingestion`, `team/text-retrieval`, `team/visual-retrieval`,
`team/reasoning`, `team/application`. Mỗi PR nêu thay đổi contract nếu có,
cách chạy, test và giới hạn. Chủ repo tích hợp PR vào main; không force-push.

Trước khi gửi PR:

```powershell
python -m pytest -q
git diff --check
cd frontend
npm run build
```

Không commit PDF riêng, embeddings, model, `.env`, cache hoặc thư mục `data/`,
`workspace/`, `models/`. Dependencies frontend dùng package-lock và `npm ci`.

## Baseline hiện có và việc chưa xong

- Có native extraction, Tesseract OCR, font/layout heuristic, native table,
  heading hierarchy, caption/reference links và expansion hai bước.
- Có hashing + BM25; Sentence Transformers adapter cần model local thật.
- Có reranker heuristic; chưa cross-encoder/visual reranker.
- Có extractive answer; verifier hiện chỉ kiểm tra ID bằng chứng, chưa kiểm
  chứng nội dung claim. `grounded` chỉ có nghĩa có evidence truy xuất.
- Viewer dùng PDF.js với canvas/text layer, zoom/nhập trang, tìm chữ qua nhiều
  trang và highlight bằng chứng. Worker/font/CMap/WASM đóng gói local; cần `npm ci`
  để script postinstall chuẩn bị assets. Tìm chữ chỉ đọc text layer gốc, chưa
  tích hợp search trên OCR vào viewer. Kết quả search trả danh sách trang và tô
  các text item chứa từ tìm; chưa có điều hướng từng lần xuất hiện như Adobe.
- Trang đang đọc và ID câu trả lời được lưu trong localStorage theo document;
  câu trả lời đầy đủ lấy lại từ history SQLite của backend.
- Persistence index JSON là baseline; app có job nền trong tiến trình và khóa
  xử lý tuần tự. Chưa có queue/worker ngoài tiến trình, version tương thích
  embedding hay tối ưu corpus lớn.
- Chưa PaddleOCR/PP-Structure, CLIP/ColPali/ColQwen, VLM, agentic retrieval,
  conversational memory và benchmark laptop.

Evaluation: mỗi người đóng góp ít nhất câu hỏi đúng/sai/thiếu bằng chứng cho
module mình và số đo chất lượng/latency. Nhóm dùng cùng tập PDF và câu hỏi có
ground truth document/page/element; không dùng riêng số test pass làm kết quả
nghiên cứu. Phải có baseline, full system và ablation theo spec đã chốt.

Mốc bàn giao sườn đạt khi người khác có thể clone, chạy PDF mẫu, hỏi và highlight
bằng chứng, rồi thay module mình qua các interface trên mà không sửa code người khác.
