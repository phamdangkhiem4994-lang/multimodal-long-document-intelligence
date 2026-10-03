# Multimodal Long-Document Intelligence

Hệ thống truy xuất, định vị và suy luận đa phương thức trên tài liệu dài bằng
kiến trúc **Hierarchical Multimodal RAG**, ưu tiên hoạt động hoàn toàn offline.

Hệ thống hướng đến các tài liệu PDF phức tạp như:

- Báo cáo thường niên, báo cáo tài chính và báo cáo doanh nghiệp.
- Bài báo khoa học, luận văn và tài liệu kỹ thuật.
- Tài liệu có văn bản, bảng biểu, hình ảnh, biểu đồ và nội dung liên kết qua
  nhiều trang.

Hệ thống giữ lại tọa độ vật lý, cấu trúc logic và quan hệ ngữ nghĩa của tài
liệu. Nhờ đó, mỗi câu trả lời có thể truy ngược về đúng tài liệu, trang và vùng
`bounding box` chứa bằng chứng.

Thiết kế và kế hoạch triển khai chi tiết nằm trong thư mục
[`docs/superpowers`](docs/superpowers).

## Trạng thái hiện tại

Backend hiện đã hỗ trợ một luồng xử lý cơ bản chạy xuyên suốt:

```text
Tải PDF lên
→ Kiểm tra tài liệu
→ Trích xuất các khối văn bản và tọa độ
→ Lập chỉ mục BM25 + dense vector
→ Hybrid retrieval + reranking
→ Evidence Graph
→ Trả lời kèm tài liệu, trang và bounding box
```

Các chức năng đã có:

- Nhận PDF có lớp văn bản bằng FastAPI.
- Trích xuất text block và tọa độ bằng PyMuPDF.
- Truy xuất BM25 và dense retrieval.
- Hợp nhất kết quả, reranking và mở rộng bằng chứng.
- Trả lời theo bằng chứng kèm `document_id`, số trang và `bbox`.
- Lưu và phục hồi chỉ mục sau khi khởi động lại backend.
- Trả trạng thái `unsupported` khi không tìm thấy bằng chứng phù hợp.

PDF scan vẫn cần tầng OCR và phân tích bố cục đang được phát triển. Bộ sinh câu
trả lời hiện tại là baseline trích xuất chạy offline.

## Cài đặt và chạy backend

Yêu cầu Python 3.11 trở lên.

```powershell
pip install -e ".[api,dev]"
uvicorn app.api.main:app --app-dir backend --reload
```

Backend mặc định chạy tại `http://127.0.0.1:8000`. Tài liệu API nằm tại
`http://127.0.0.1:8000/docs`.

## Tải lên và lập chỉ mục PDF

```powershell
curl.exe -X POST http://127.0.0.1:8000/documents `
  -F "file=@E:\path\to\document.pdf;type=application/pdf"
```

API trả về `document_id`. Dùng ID này để đặt câu hỏi cho đúng tài liệu:

```powershell
$body = @{
  question = "Doanh thu được báo cáo là bao nhiêu?"
  document_id = "<document_id>"
  top_k = 5
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/query `
  -ContentType "application/json" `
  -Body $body
```

## Embedding offline và lưu chỉ mục

Provider mặc định là `hashing`, không cần tải model và phù hợp để chạy thử trên
máy offline mới. Để dùng model Sentence Transformers thật, hãy chép toàn bộ thư
mục model vào máy trước khi chạy backend:

```powershell
$env:MLDI_TEXT_EMBEDDING_PROVIDER = "sentence-transformers"
$env:MLDI_TEXT_EMBEDDING_MODEL = "E:\DACN\models\text-embedding"
$env:MLDI_TEXT_EMBEDDING_DEVICE = "cpu"
$env:MLDI_DATA_DIR = "E:\DACN\data"

uvicorn app.api.main:app --app-dir backend --reload
```

Trên máy phát triển có RTX 3060, có thể đổi thiết bị thành `cuda` sau khi xác
nhận model vừa VRAM. Trên laptop RTX 3050 4 GB, nên bắt đầu với `cpu` hoặc model
nhẹ để tránh thiếu VRAM.

Adapter luôn đặt `local_files_only=True`. Nếu thiếu model local, backend sẽ báo
lỗi ngay khi khởi động thay vì tải dữ liệu mạng trong lúc demo.

Chỉ mục lexical, vector embedding và metadata bằng chứng được lưu tại
`$MLDI_DATA_DIR/indexes/hierarchical-index.json`, sau đó tự động phục hồi khi
backend khởi động lại.

## Chạy kiểm thử

```powershell
python -m pytest -q
```

## Hướng phát triển tiếp theo

- OCR theo từng trang cho PDF scan và hybrid.
- Document Layout Analysis cho heading, paragraph, table, figure và caption.
- Trích xuất và chuẩn hóa bảng biểu.
- CLIP/visual document retrieval.
- Multimodal reranker và VLM reasoning.
- Giao diện React, PDF viewer và click citation để highlight đúng vùng tài liệu.
- Benchmark, ablation study và đo RAM, VRAM, latency trên hai máy mục tiêu.

