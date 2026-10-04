# Chọn đoạn và ô bảng chứa đáp án

Thay đổi này xử lý một lỗi của baseline: trang liên quan đã được truy xuất nhưng
answer generator trả heading/caption hoặc lấy sai dòng/cột thay vì số liệu cần hỏi.

## Luồng xử lý

- Ingestion bổ sung dò bảng numeric không có đường kẻ bằng vị trí words trên PDF.
  Hỗ trợ header năm và một số header thí nghiệm như Precision, Recall, F1-score,
  Số câu và Thời gian. Giữ rows, cell_bboxes, unit và bbox bảng; không thay số liệu gốc.
  Chỉ nhận bảng khi có ít nhất hai dòng dữ liệu được căn theo cột.
- Reranker ưu tiên nội dung có dữ liệu và bảng được hỏi đích danh. Heading được
  giảm trọng số ở câu hỏi nội dung. Caption vẫn được giữ làm mốc tìm hình/bảng và
  mở rộng evidence; generator giảm ưu tiên dùng caption làm câu trả lời trực tiếp.
- Generator chọn ô theo năm/cột và label dòng. Kiểm tra bảng số mấy, unit,
  phạm vi dịch vụ/khối, hop depth và tên phương pháp khi được ghi rõ.
- Text fallback tránh chọn năm khác, và không đưa bảng đã bị loại vì caption/unit
  trở lại câu trả lời. Không còn evidence phù hợp thì trả trạng thái unsupported.

`metadata.answer_evidence_ids` ghi ID của evidence dùng cho đáp án đã chọn;
`metadata.selected_cells` ghi row/column index, header, label, giá trị, unit và bbox
nếu có. Đây là dấu vết chọn ô, chưa phải bộ kiểm chứng ngữ nghĩa cho từng claim.

## Giới hạn

Đây là heuristic offline, không thay thế layout model hoặc reranker ngữ nghĩa.
Bảng có ô gộp, label nhiều dòng, header nhiều tầng, chữ trong ảnh scan và layout
không căn cột vẫn có thể chưa đọc được. Metadata unit chỉ dùng từ nguồn; không đổi
tiền tệ hoặc tự suy ra unit từ câu hỏi. Hỏi nhiều chỉ tiêu hoặc phải tính toán/kết hợp
lời giải thích vẫn cần bước tổng hợp tiếp theo. VLM gating và phát hiện prompt echo
chưa được thay đổi trong milestone này.

Bảng mới chỉ có sau khi **ingest lại PDF**. Thay model/profile để dựng lại vector
từ DocumentIR cũ không tự tạo rows mới. Có thể upload lại PDF qua UI hoặc gọi
`POST /ingest-and-index` với path local sau khi backend dùng code mới.

Chạy các test chọn ô và constraints:

```powershell
python -m pytest backend/tests/test_answer_selection.py backend/tests/test_selection_constraints.py -q
```

Benchmark giữ nguyên bộ câu/đáp án v1, dùng hashing:384 + heuristic reranker:

```powershell
$env:PYTHONPATH='backend'
$env:PYTHONUTF8='1'
python -m app.evaluation.benchmark --dataset docs/evaluation/complex-documents-v1.json --mode text_only --output workspace/benchmarks/complex-v1/answer-selection-text
```

JSON/CSV từng câu vẫn ở workspace, không commit PDF/model/cache.
