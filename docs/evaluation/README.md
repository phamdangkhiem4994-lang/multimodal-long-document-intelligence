# Benchmark offline

## FAISS (CPU) và NumPy

Runtime mặc định dùng `numpy`. Để dùng FAISS (IndexFlatIP trên vector chuẩn hóa,
tìm kiếm cosine **exact**, không dùng cloud), cài `python -m pip install faiss-cpu`
trước khi chạy offline và đặt `MLDI_VECTOR_STORE_PROVIDER=faiss`. Nếu thiếu thư viện
thì runtime báo lỗi phụ thuộc, không tự động tải/cài. Cả text và visual embedding
đều dùng backend đã chọn; file index JSON hiện có vẫn dùng được khi chuyển backend.

Đo độ tương đồng thứ hạng và thời gian truy vấn vector trong môi trường cố định:

```powershell
$env:PYTHONPATH='backend'
python -m app.evaluation.vector_store_benchmark --items 3000 --dimensions 384 --queries 80 --k 10 --output workspace/benchmarks/vector-store.local/report.json
```

Chạy cùng benchmark end-to-end hai lần để đối chứng quality/định vị thực tế:

```powershell
python -m app.evaluation.benchmark --dataset docs/evaluation/complex-documents-v1.json --mode text_only --vector-store numpy --output workspace/benchmarks/faiss-compare.local/numpy
python -m app.evaluation.benchmark --dataset docs/evaluation/complex-documents-v1.json --mode text_only --vector-store faiss --output workspace/benchmarks/faiss-compare.local/faiss
```

So sánh trong cùng máy, cấu hình embedding/reranker, corpus và SHA256. Benchmark
vector thuần sử dụng vector random lặp lại theo seed, chỉ đo tốc độ/độ nhất quán
top-k của **index**, không phải Recall@K theo nhãn tài liệu, ngữ nghĩa hay độ đúng
câu trả lời. Benchmark end-to-end bao gồm ingestion, fusion, reranking và generation;
`page_recall` đo evidence trong câu trả lời, không phải retrieval candidate recall.

Xem [chọn đoạn và ô bảng chứa đáp án](ANSWER-SELECTION.md) để hiểu yêu cầu ingest
lại PDF và các giới hạn của reader hiện tại.

Chạy từ E:\DACN bằng PowerShell. Mỗi cấu hình chạy trong một process riêng;
runner tạo index trong RAM và không ghi đè dữ liệu của app.
Dependency đo RAM: `python -m pip install -e ".[evaluation]"` (cài khi chuẩn bị môi trường).

```powershell
$env:PYTHONPATH='backend'
$env:PYTHONUTF8='1'
python -m app.evaluation.benchmark --dataset docs/evaluation/slides-regression.json --mode text_only --output workspace/benchmarks/text-only
python -m app.evaluation.benchmark --dataset docs/evaluation/slides-regression.json --mode ocr_text --output workspace/benchmarks/ocr-text
python -m app.evaluation.benchmark --dataset docs/evaluation/slides-regression.json --mode ocr_vlm --vlm-model models/vlm-smolvlm2-500m --output workspace/benchmarks/ocr-vlm
```

`visual_vlm` cần thêm `--visual-model` trỏ đến CLIP/SigLIP đã tải local.
Thiếu model hoặc Tesseract thì runner dừng với lỗi; không tự tải model.
Các cấu hình dùng hashing 384 và heuristic reranker để cố định phần text retrieval.
`text_only` tắt OCR; `ocr_text` bật OCR; hai cấu hình VLM bật local reasoner.
VLM vẫn chịu cơ chế gating của app. `vlm_cases` ghi số câu thực sự gọi VLM;
không dùng tên cấu hình làm bằng chứng rằng VLM đã chạy.

Mỗi lần chạy xuất `report.json` và `cases.csv` trong thư mục output.
EM/F1 là khớp chuỗi/token, **không phải accuracy ngữ nghĩa**. Page hit đo có ít
nhất một trang đúng; page precision/recall đo toàn bộ tập trang evidence trong câu trả lời,
không phải Recall@K của retrieval. Câu lỗi vẫn nằm trong mẫu số với điểm 0.
Đáp án chuẩn do người gán nhãn, có thể có nhiều cách diễn đạt trong `answers`.

Latency tính cả tải model lần đầu; báo cáo mean và p95, chưa có warmup.
RSS được lấy mẫu mỗi 50 ms cho process benchmark trong pha query; cài `psutil`
nếu muốn số RAM. VRAM là peak allocation/reservation của PyTorch nếu chạy CUDA,
không phải toàn bộ bộ nhớ GPU của hệ điều hành. Giá trị không đo được là null.

Ba câu trong `slides-regression.json` chỉ là smoke/regression set, có trang chỉ
định sẵn và chưa đại diện chất lượng truy xuất tài liệu dài. Nhóm cần bổ sung
câu không chỉ định trang, câu đa trang, bảng/biểu đồ/công thức và câu không có
đáp án trên báo cáo doanh nghiệp và tài liệu khoa học; dùng tập giữ riêng để đánh giá.
Sửa đường dẫn PDF trong `documents` khi chuyển máy; PDF và kết quả chạy ở workspace
không đưa vào Git. Không dùng các câu regression đã tối ưu để tuyên bố accuracy tổng thể.

## Bộ tài liệu phức hợp tiếng Việt v1

`complex-documents-v1.json` có 16 câu trên báo cáo thường niên FPT 2024
(213 trang) và bài báo TNU về tra cứu kiến thức CSDL (9 trang).
Nguồn: [FPT](https://fpt.com/vi/nha-dau-tu/bao-cao-thuong-nien),
[TNU](https://jst.tnu.edu.vn/jst/article/download/15000/pdf).
Bài báo ngắn dùng kiểm tra công thức/sơ đồ; báo cáo doanh nghiệp dùng kiểm tra tài liệu dài.
Các câu mới không ghi số trang trong câu hỏi. Có text, bảng + chú thích,
phép tính trên bảng, biểu đồ, sơ đồ, công thức, liên kết đa trang và câu không có đáp án.

```powershell
python scripts/prepare_evaluation_documents.py
$env:PYTHONPATH='backend'
$env:PYTHONUTF8='1'
python -m app.evaluation.benchmark --dataset docs/evaluation/complex-documents-v1.json --mode text_only --output workspace/benchmarks/complex-v1/text-only
python -m app.evaluation.benchmark --dataset docs/evaluation/complex-documents-v1.json --mode ocr_text --output workspace/benchmarks/complex-v1/ocr-text
```

Script chuẩn bị tải PDF lần đầu, kiểm tra định dạng và SHA256; có file đúng hash thì
không truy cập mạng. PDF vẫn ở workspace và không được commit. Runner cũng kiểm tra
hash trước ingestion, giúp tránh dùng đáp án gán cho phiên bản khác.

Đáp án được trợ lý soạn và đối chiếu với văn bản cùng trang render, **chưa có review
độc lập của nhóm**. Đây là tập development-evaluation, chưa phải test set giữ kín.
Mỗi thành viên cần rà soát đáp án, đơn vị, trang nguồn và các vị trí lặp lại hợp lệ;
chỉ sử dụng bản đã xác nhận khi báo cáo kết quả chính thức. Gold pages hiện chỉ ghi
vị trí tham chiếu đã chọn, chưa liệt kê mọi trang lặp lại cùng thông tin.

`by_category` phân tách điểm theo loại câu hỏi. `all_pages_covered` đòi đủ tất cả
gold pages của câu đa trang, nhưng không chứng minh hệ thống đã suy luận đúng.
Câu `answerable: false` dùng `pages: []`; loại khỏi các điểm định vị trang.
`abstention_accuracy` chỉ chấm các câu này: trả `grounding_status: unsupported`
là từ chối đúng, lỗi chạy hoặc trả grounded là thất bại. EM/F1 vẫn giữ riêng.
Đây là tiêu chí trạng thái của API, chưa thay thế review ý nghĩa của câu trả lời.

### Ghi chú hiệu năng lexical

Khi chạy tài liệu 213 trang, tầng lexical cũ tính document frequency bằng cách
tokenize lại toàn bộ corpus bên trong vòng lặp từng ứng viên. Thống kê tần suất và
độ dài hiện được cập nhật khi thêm/thay đoạn văn; truy vấn chỉ tokenize câu hỏi.
Từ 15/10/2026, `BM25Index` sử dụng Okapi BM25 với document term frequency,
TF saturation, IDF và chuẩn hóa độ dài tài liệu. Bộ kiểm thử bao gồm thay thế
tài liệu, độ dài, lặp từ và corpus rỗng. Các benchmark chạy trước thay đổi này
sử dụng bộ chấm IDF cũ, vì vậy không nên gộp các kết quả cũ và mới thành một
phép so sánh không có ghi chú phiên bản. Phiên benchmark nhỏ 16 câu ghi nhận
giảm page recall sau khi chuyển sang BM25; cần hiệu chỉnh fusion trên tập
development khác và đánh giá lại bằng tập held-out có nhãn độc lập.

### Kiểm thử hồi quy bằng báo cáo cục bộ

Các bài kiểm tra tổng hợp chạy độc lập với PDF và chỉ mục riêng trên máy.
Kiểm thử báo cáo thật chỉ chạy khi được bật rõ ràng bằng biến môi trường:

```powershell
$env:MLDI_RUN_CORPUS_TESTS = '1'
$env:MLDI_VINGROUP_INDEX_PATH = 'E:\fixtures\vingroup-index.json'
python -m pytest backend/tests/test_vingroup_index_recall.py -q

$env:FPT_REPORT_PDF = 'E:\fixtures\fpt-2024-vi.pdf'
python -m pytest backend/tests/test_chart_resolver.py -q -k real_pdf
```

Các đường dẫn trên là ví dụ; thay bằng fixture tương ứng trên máy. Không đưa
PDF hoặc chỉ mục vào Git. Không dùng chỉ mục ứng dụng hiện tại để tự kích hoạt
các kiểm thử báo cáo này.

### Giới hạn số lần gọi OCR trên trang phức hợp

PDF FPT dùng hàng nghìn vùng ảnh, có nhiều dải trang trí dưới 2 PDF points.
Ingestion giữ các vùng này làm visual evidence, nhưng không gọi OCR cho dải quá mỏng.
Trang native có hơn 8 vùng ảnh đủ kích thước được OCR cả trang một lần;
trang ít vùng vẫn OCR theo bbox. Trang scan/corrupt vẫn đi theo route OCR cả trang cũ.
Như vậy giới hạn số subprocess OCR mà không xóa hình/bảng khỏi tài liệu.
OCR cả trang có thể trùng text native; cần kiểm tra chất lượng trên corpus mới khi
đổi ngưỡng. Có thể đặt `$env:OMP_THREAD_LIMIT='1'` khi chạy batch để hạn chế
Tesseract tranh luồng; ghi cấu hình này và tải nền khi đo latency.
