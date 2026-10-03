# Multimodal Long-Document Intelligence

**Nhóm 5 người bắt đầu tại [hướng dẫn bàn giao](docs/team/HANDOFF.md)**:
phân công module, contract v1, cách chạy backend/frontend, PDF mẫu và checklist PR.

App hiện có tìm kiếm thư viện, lưu trữ/khôi phục tài liệu, lịch sử hỏi đáp
kèm bằng chứng và theo dõi xử lý upload nền. Lịch sử vẫn còn sau khi tải lại
trang hoặc khởi động lại backend; dữ liệu được lưu local trong `data/`.

PDF viewer dùng PDF.js chạy local: nhập số trang, zoom, tìm chữ qua nhiều trang,
chọn text và bấm bằng chứng để cuộn tới vùng highlight. App nhớ trang đang đọc
và câu trả lời đang xem. Tìm chữ trong viewer dùng lớp text gốc của PDF; tài liệu
scan có thể tìm nội dung OCR qua phần hỏi đáp.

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
→ Lập chỉ mục BM25 + dense text + visual vector
→ Hybrid multimodal retrieval + visual-aware reranking
→ Evidence Graph
→ VLM local khi có bằng chứng hình/bảng/biểu đồ
→ Trả lời kèm tài liệu, trang và bounding box
```

Các chức năng đã có:

- Nhận PDF có lớp văn bản bằng FastAPI.
- Trích xuất text block và tọa độ bằng PyMuPDF.
- Truy xuất BM25 và dense retrieval.
- Render trang/crop figure, chart, table và formula để lập visual index bằng
  CLIP hoặc SigLIP khi profile cho phép.
- Hợp nhất lexical + dense text + visual retrieval, sau đó rerank có giữ tín
  hiệu visual cho câu hỏi về hình, bảng và biểu đồ.
- Câu hỏi ghi rõ `trang N`/`page N` được neo trực tiếp vào evidence của đúng
  trang trước khi reasoning, tránh kéo nhầm slide có nội dung gần giống.
- Trả lời theo bằng chứng kèm `document_id`, số trang và `bbox`.
- Adapter VLM local đọc trực tiếp crop evidence từ PDF nguồn, kết hợp cùng text
  context và giữ nguyên provenance của bằng chứng trong câu trả lời.
- Với câu hỏi không mang visual intent, nếu OCR/text evidence đã bao phủ tốt câu
  hỏi thì hệ thống ưu tiên đường extractive nhanh; VLM chỉ được gọi khi text chưa
  đủ hoặc người dùng hỏi trực tiếp về hình/bảng/biểu đồ.
- Lưu và phục hồi chỉ mục sau khi khởi động lại backend.
- Trả trạng thái `unsupported` khi không tìm thấy bằng chứng phù hợp.

PDF scan/hybrid được OCR tự động khi máy có Tesseract. Phân tích bố cục
hiện dùng font để nhận diện heading/caption, vùng ảnh embedded và bộ nhận diện
bảng native của PyMuPDF. Profile nhẹ vẫn dùng baseline trích xuất; profile có
VLM sẽ lazy-load model local khi thật sự gặp evidence thị giác. OCR chưa tái
dựng hàng/cột của bảng scan.

Heading được dùng để tạo section/subsection và gán element vào section. Bảng
và hình được ghép với caption theo loại và khoảng cách trên trang; tham chiếu
như `Table 1` hoặc `Bảng 1` tạo relation để mở rộng evidence tối đa hai bước.
Đây là quy tắc heuristic, chưa phải layout/semantic model hoàn chỉnh.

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

## Model Manager và VLM local

App có Model Manager theo kiểu chọn profile phần cứng. Model được tải về theo
yêu cầu và sau đó inference hoàn toàn từ thư mục local; model binary/cache không
được đưa lên Git.

- **Lite**: hashing embedding + heuristic reranker, tắt visual model và VLM.
  Dùng khi máy quá yếu hoặc cần chế độ fallback nhẹ nhất.
- **Lite Vision**: hashing embedding + heuristic reranker, không giữ visual
  embedding model trong RAM nhưng vẫn dùng SmolVLM2 500M khi evidence có hình,
  bảng hoặc biểu đồ. Đây là profile được khuyên dùng cho laptop 8 GB RAM /
  RTX 3050 4 GB. Với slide nhiều chữ, OCR được ưu tiên trước vì ổn định và nhanh
  hơn việc bắt VLM 500M tự đọc toàn bộ chữ nhỏ trong ảnh.
- **Balanced**: Multilingual E5 Small + mMARCO reranker + CLIP ViT-B/32 +
  SmolVLM2 2.2B Instruct.
- **Quality**: Multilingual E5 Base + mMARCO reranker + SigLIP Base 224 +
  Qwen2.5-VL 3B Instruct, phù hợp hơn với desktop RTX 3060 12 GB.

Để chạy các model ML/VLM cần cài thêm dependencies:

```powershell
pip install -e ".[api,dev,ml]"
```

Việc bấm tải model trong Model Manager cần mạng ở lần tải đầu. Khi đã có đầy đủ
thư mục model local, quá trình index/query/VLM không tự truy cập mạng. Hiện repo
chỉ chứa adapter và cấu hình profile; chưa kèm trọng số CLIP/SigLIP/VLM.

Thiết bị VLM mặc định là `auto`: nếu PyTorch thấy CUDA thì VLM dùng GPU; nếu
không có CUDA thì chạy CPU. Khi chuyển model lên GPU bị CUDA out-of-memory,
adapter tự rơi về CPU thay vì làm hỏng toàn bộ query. Có thể ép thiết bị bằng
`MLDI_VLM_DEVICE=cpu` hoặc `MLDI_VLM_DEVICE=cuda`.

Chỉ mục lexical, vector embedding và metadata bằng chứng được lưu tại
`$MLDI_DATA_DIR/indexes/hierarchical-index.json`, sau đó tự động phục hồi khi
backend khởi động lại.

## Chạy kiểm thử

```powershell
python -m pytest -q
```

## OCR cho PDF scan và hybrid

Cài dependencies Python bằng `pip install -e ".[api,dev,ocr]"`. Máy chạy cần
cài Tesseract riêng, cùng file ngôn ngữ `vie.traineddata` và `eng.traineddata`
trong thư mục `tessdata`. Các file này phải có sẵn trước khi chạy offline.

Provider mặc định là `auto`. Backend sẽ tìm `tesseract` trong `PATH`, sau đó thử
vị trí cài đặt Windows phổ biến `C:\Program Files\Tesseract-OCR\tesseract.exe`.
Nếu repository có đủ ngôn ngữ trong `data/ocr/tessdata`, thư mục này được dùng
tự động. Nếu không tìm thấy Tesseract thì OCR được bỏ qua và tài liệu vẫn được
ingest ở trạng thái `partial` thay vì làm backend lỗi khởi động.

```powershell
$env:MLDI_OCR_PROVIDER = "tesseract"
$env:MLDI_OCR_LANGUAGE = "vie+eng"
$env:MLDI_TESSERACT_EXECUTABLE = "C:\Program Files\Tesseract-OCR\tesseract.exe"
$env:MLDI_TESSDATA_DIR = "E:\DACN\data\ocr\tessdata"
uvicorn app.api.main:app --app-dir backend --reload
```

Kiểm tra ngôn ngữ trong thư mục local bằng:

```powershell
& "C:\Program Files\Tesseract-OCR\tesseract.exe" `
  --tessdata-dir "E:\DACN\data\ocr\tessdata" --list-langs
```

Máy phát triển đã có `vie` từ repository chính thức `tesseract-ocr/tessdata_fast`
và `eng` trong thư mục trên. Test integration đã đọc được chữ có dấu và số liệu
trong ảnh tiếng Việt tạo từ font Arial. Điều này chưa xác nhận chất lượng trên
bộ báo cáo/paper scan thực tế. Các file model nằm trong `data/`, không đưa lên Git;
khi demo trên laptop cần chép thư mục `tessdata` sang máy đó.

Router gọi OCR cho trang thiếu text hoặc lớp text chứa nhiều ký tự lỗi. Trang
có text kèm ảnh embedded được OCR riêng vùng ảnh; văn bản native vẫn được giữ.
Bảng native được lưu cả dữ liệu hàng/cột và chuỗi text để truy xuất.
OCR chạy từng trang ở 180 DPI, có timeout 90 giây mỗi trang. Tọa độ OCR được
quy đổi về PDF points để dùng chung với vùng bằng chứng từ native extraction.

API upload/ingest trả `status: partial` và `warnings` nếu một trang không OCR
được. Các trang còn lại vẫn có thể truy vấn. Nhận diện layout phức tạp bằng
model và PaddleOCR/PP-Structure vẫn cần triển khai tiếp.

## Hướng phát triển tiếp theo

- PaddleOCR/PP-Structure và phân tích layout bằng model.
- Cải thiện router cho font mã hóa sai nhưng không có ký tự lỗi rõ ràng.
- Tái dựng bảng scan và đánh giá độ chính xác ghép caption trên tài liệu thật.
- Benchmark visual retrieval + VLM reasoning trên bộ tài liệu thật và làm
  ablation giữa text-only, visual retrieval và VLM.
- Nghiên cứu quantization/offload cho VLM để profile có vision chạy thực tế tốt
  hơn trên laptop 8 GB RAM / RTX 3050 4 GB.
- Giao diện React, PDF viewer và click citation để highlight đúng vùng tài liệu.
- Benchmark, ablation study và đo RAM, VRAM, latency trên hai máy mục tiêu.

# Đánh giá offline

Bộ chạy benchmark xuất JSON/CSV cho từng cấu hình text, OCR và VLM.
Xem [hướng dẫn benchmark](docs/evaluation/README.md). Bộ ba câu slide hiện tại
chỉ dùng kiểm tra regression; cần thêm dữ liệu giữ riêng trước khi báo cáo chất lượng tổng thể.
