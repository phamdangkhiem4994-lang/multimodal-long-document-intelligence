# Benchmark offline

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
