# Review đáp án cho bộ tài liệu tiếng Việt

`complex-documents-v1.json` hiện là nhãn do trợ lý soạn, đã đối chiếu text và render
nhưng chưa được hai người trong nhóm xác nhận. Dùng làm tập phát triển ban đầu.

Phân công theo loại câu: một người kiểm tra báo cáo doanh nghiệp, một người kiểm tra
bài báo, người thứ ba giải quyết bất đồng. Hai người còn lại chạy hệ thống trên desktop
và laptop, ghi cấu hình/model thực tế vào báo cáo.

Với mỗi câu, người review mở PDF gốc và kiểm tra:

1. Câu hỏi có thể trả lời từ tài liệu; không cần kiến thức bên ngoài hoặc năm chưa có số liệu.
2. Đáp án đúng cột/năm, đơn vị, dấu thập phân; phép tính có thể kiểm tra độc lập.
3. Biểu đồ được đọc theo trục và chú giải, không suy luận từ thứ tự text extraction.
4. `pages` dùng số thứ tự PDF bắt đầu từ 1, không dùng số trang in trên bài báo.
5. Câu đa trang thực sự cần kết hợp các vị trí đó; nếu cùng thông tin lặp ở trang khác,
   ghi nhận các vị trí thay thế để không đánh trượt evidence hợp lệ.
6. Câu không có đáp án phải rà soát toàn tài liệu; kế hoạch/dự báo không phải số thực hiện.

Ghi tên reviewer, ngày review, quyết định và lý do sửa vào bản sao nhãn của nhóm.
Không sửa đáp án theo output model để làm điểm đẹp. Đáp án chuẩn mô tả đủ các ý;
EM/F1 có thể thấp với cách diễn đạt khác, nên review thủ công thêm tính đúng,
đủ, không bịa và khả năng định vị từng ý.

Sau giai đoạn phát triển, tạo một test set mới với tài liệu/câu hỏi chưa dùng để sửa
thuật toán. Chốt nhãn trước khi chạy. Tách kết quả theo tài liệu dài/ngắn, loại câu
hỏi, model thực sự được gọi và trạng thái fallback. Không báo cáo 16 câu phát triển
này như một benchmark chuẩn hoặc thành tích trên dữ liệu giữ kín.
