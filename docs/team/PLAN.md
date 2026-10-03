# Kế hoạch chốt sườn bàn giao

Phạm vi được nhóm trưởng chốt: contract chung, cấu hình/provider và lỗi,
React/API client/PDF viewer, dữ liệu mẫu/hướng dẫn/tiêu chí và checkpoint GitHub.

1. Kiểm tra contract hiện có; thêm test IR và các API library/page/source/query.
2. Chuẩn hóa IR ingestion, schema query/answer, API status và lỗi 400/404/422.
3. Khởi tạo React/TypeScript/Vite, API client và viewer có overlay PDF points.
4. Viết HANDOFF tiếng Việt, owner từng module, giới hạn baseline và PDF mẫu.
5. Chạy pytest, build frontend, smoke test trình duyệt upload/query/citation.
6. Commit các thay đổi thuộc sườn/OCR hiện tại, push checkpoint main và xác nhận SHA.

Sườn không được coi là hoàn thành toàn bộ spec multimodal; các model, benchmark
và tối ưu laptop tiếp tục do năm thành viên phụ trách.
