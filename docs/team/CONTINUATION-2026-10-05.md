# Tiếp tục retrieval và kiểm tra đầu ra VLM — 05/10/2026

Trạng thái: đang phát triển trên `feat/multimodal-rag-root`; chưa commit/push.

## Thay đổi trong lượt tiếp tục

- Dùng chung nhận diện visual intent cho hybrid retrieval và reranker. Câu hỏi
  về đồ thị tri thức/tra cứu không tự động được coi là đọc biểu đồ; yêu cầu
  hình minh họa, biểu đồ hoặc công thức vẫn giữ đường visual.
- Câu hỏi có nhiều vế tách bằng `, và` hoặc dấu chấm phẩy được truy xuất thêm
  từng vế (tối đa 3 vế, tối đa 3 hit/vế). Giữ các seed ban đầu và hợp nhất theo
  evidence ID trước khi mở rộng graph. Không sửa `select_year_cells` hay
  `select_metric_row`.

## Kiểm chứng

- `python -m pytest backend/tests -q`: **166 passed**, một warning Starlette/httpx.
- `git diff --check`: exit 0; chỉ cảnh báo chuyển LF sang CRLF.
- PDF TNU thật, câu `paper-claim-evidence`: trước có trang 1/2/6/8; sau có
  1/2/6/7/8. Evidence trang 7 chứa đoạn F1 97% / 91% / 81% theo độ sâu.
- Benchmark text-only 16 câu:
  `workspace/benchmarks/complex-v1/retrieval-clause-recovery/report.json`.
  Không lỗi runtime; page recall 1,0; all-pages-covered 1,0; page precision
  0,3726; token F1 0,1934; refusal 2/2.

So với báo cáo cũ `claim-verification-text-only-structured-gating`, page recall
tăng từ 0,9643 lên 1,0, nhưng token F1 giảm từ 0,2124 xuống 0,1934. Đây là so sánh
gộp cả các guard đầu ra đã sửa trước lượt này, không phải ablation riêng của
truy xuất từng vế. Hai câu tính toán/tổng hợp trước trả thiếu yêu cầu hiện từ
chối; chưa được coi là cải thiện chất lượng trả lời toàn diện.

## Chưa giải quyết

`paper-claim-evidence` đã phục hồi trang 7 nhưng generator vẫn chọn đoạn mô tả
bộ dữ liệu, chưa tổng hợp đúng so sánh KG/baseline và xu hướng theo độ sâu.
Cần chọn span/claim theo từng vế và giữ provenance, không chỉ thêm trang.

Chart/formula vẫn cần kiểm chứng local VLM thật và crop phù hợp. Test pass
không chứng minh SmolVLM đọc đúng các trang dày thông tin. Nhãn benchmark
hiện là development, chưa có review độc lập của nhóm.
