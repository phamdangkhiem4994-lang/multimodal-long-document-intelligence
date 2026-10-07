# Design Spec — Structured Synthesis và provenance đa trang

**Ngày:** 2026-10-07
**Trạng thái:** Phương án B đã được duyệt; bản đặc tả chờ review
**Phạm vi:** Ưu tiên 3 của Offline Hierarchical Multimodal RAG

## 1. Vấn đề và mục tiêu

Hiện QueryPipeline truy xuất, mở rộng evidence, kiểm tra sufficiency rồi chọn một selector để trả lời. Các selector ở answer_selection.py đã biết chọn ô bảng chính xác, tính chênh lệch và tăng trưởng bằng Decimal; generator.py cũng có nhánh xử lý câu hỏi nhiều vế. Tuy nhiên, phép tính hiện phụ thuộc vào các ô cùng một bảng, metadata phép tính chưa gắn riêng từng kết luận, và các câu nhiều vế có thể mất kết luận vì chọn kết quả đầu tiên.

**Mục tiêu:** Tổng hợp câu trả lời từ nhiều trang/bảng/đoạn văn mà mỗi kết luận đều có nguồn kiểm tra được. Một phép tính chỉ được dùng khi đã xác thực đủ toán hạng, ngữ cảnh, đơn vị và kết quả. Dữ liệu bảng có cấu trúc phải hoạt động offline, không phụ thuộc VLM.

Tiêu chí thành công:

- Giải được câu nhiều vế gồm kết luận số học và kết luận văn bản nằm ở hai trang khác nhau; lưu nguồn độc lập cho từng kết luận.
- Giải được phép tính mà toán hạng ở hai bảng hoặc hai trang của cùng tài liệu, khi metric, thời kỳ và đơn vị khớp duy nhất.
- Không ghi nhãn grounded khi thiếu toán hạng, không thể phân biệt bảng/metric, xung đột đơn vị, sai chiều phép tính hoặc kết luận thiếu nguồn.
- Giữ kết quả và cách chọn ô bảng đang đúng, không làm giảm regression retrieval/page recall.
- Frontend có thể đi từ kết luận hoặc toán hạng đến trang/ô bảng tương ứng.

## 2. Quyết định và phạm vi

Chọn **Structured Synthesis Layer** với luồng:

~~~text
Question
  -> retrieval + decomposition + evidence expansion (giữ hiện trạng)
  -> evidence sufficiency / caller claim verification
  -> question requirements (vế hỏi, kỳ, metric, phép toán)
  -> fact extraction (text + selected table cells)
  -> calculation engine (Decimal + validation)
  -> claim synthesis + deterministic proof validation
  -> grounded answer + claim-level provenance
  -> frontend citation navigation
~~~

Lớp này là một module độc lập đặt giữa evidence preparation và response generation. Không thay thế indexer, evidence graph, OCR, VLM, hoặc caller-supplied ClaimVerifier. Không dựng reasoning graph tổng quát, không dùng dữ liệu FPT hoặc từ khóa benchmark làm logic cố định. Scope đầu tiên là các phép trừ, tăng trưởng tương đối, chênh lệch điểm phần trăm, kết hợp kết luận trích xuất; hỗ trợ thêm loại phép toán sau bằng interface chung.

## 3. Các đơn vị và hợp đồng

### 3.1. Requirement

Mỗi vế cần trả lời có: requirement_id, question_text, kind (extractive / comparison / growth / percentage_point_difference), metric/topic, requested_years, requested_unit và document_scope. Việc phân vế dùng quy tắc decomposition có giới hạn hiện có; câu một vế vẫn là một requirement. Không tự suy diễn năm gốc, trừ quy tắc năm liền trước đã được hiện thực và có đủ bằng chứng.

### 3.2. Fact và nguồn

Fact giữ fact_id, meaning (metric/entity/scope), period, normalized_unit, parsed_value khi định lượng, raw_value, raw_text, và danh sách SourceRef.

SourceRef chứa evidence_id, document_id, page, bbox (nếu có), row_index, column_index, header, label, raw_value và optional text span. Bảng phải lấy vị trí ô thực từ metadata.rows và cell_bboxes; đoạn văn giữ vị trí evidence thực, không tạo bbox giả. Fact thiếu source không được đưa vào proof.

Lớp extraction tái sử dụng select_year_cells(), select_metric_row() và các ràng buộc _table_matches()/_row_matches() để tìm ô; bổ sung phương thức đọc các Fact ứng viên từ nhiều bảng. Ưu tiên ứng viên khớp rõ metric, kỳ, đơn vị, document và scope; nếu có nhiều phương án đồng hạng với giá trị khác nhau thì đánh dấu ambiguous thay vì chọn tùy tiện. Tuyệt đối không đổi nguyên tắc chọn ô hoặc tạo giá trị còn thiếu.

### 3.3. Calculation

Calculation giữ calculation_id, operation, operand_fact_ids theo thứ tự, result Decimal ở dạng chuỗi, result_unit và validation_status. Metadata provenance có SourceRef của từng toán hạng; phép tính không được chỉ trỏ về bảng đầu tiên.

Engine kiểm tra:

1. Mỗi toán hạng tồn tại, parse được và có nguồn phù hợp với requirement.
2. Các toán hạng cùng metric/entity/document_scope; kỳ đúng theo câu hỏi, duy nhất, không lẫn dòng hoặc năm khác.
3. Đơn vị tương thích sau khi chuẩn hóa các cách viết tương đương; không tự đổi tỷ thành triệu, USD thành VND hoặc % thành điểm phần trăm nếu thiếu quy tắc minh bạch.
4. Tính lại bằng Decimal, xử lý số chia cho 0, ghi hướng trừ và quy tắc làm tròn; từ chối trường hợp không xác định dấu.
5. Duy trì raw_value và quy ước dấu phân cách số từ nguồn. Nếu dấu chấm/phẩy mơ hồ và không phân giải được từ bảng/ngữ cảnh, không tự suy ra giá trị.

Chỉ Calculation có validation_status=valid mới có thể hỗ trợ claim.

### 3.4. Claim, proof và chính sách trả lời

SynthesisClaim có claim_id, requirement_id, text, status (supported / unsupported), evidence_ids, source_refs, calculation_ids (nếu có), và reason khi bị từ chối. Claim số học chỉ supported khi các phép tính liên quan valid và mọi toán hạng có nguồn. Claim trích xuất chỉ supported khi đoạn nguồn trực tiếp trả lời đúng requirement, qua kiểm tra ràng buộc và polarity; không coi lexical overlap đơn thuần là chứng minh ngữ nghĩa đầy đủ.

Mọi requirement bắt buộc phải có ít nhất một claim supported. Nếu thiếu một vế, phép tính invalid hoặc các ứng viên nguồn mâu thuẫn không giải được, câu trả lời cuối giữ **grounding_status=unsupported**, kèm reason để debug; không gửi kết luận một phần dưới dạng đáp án đã xác minh. Sau supplemental retrieval hiện có, engine có thể chạy lại đúng một lần trên evidence đã bổ sung. VLM chỉ dùng theo nhánh visual vốn có, không dùng để hợp thức hóa phép tính thiếu toán hạng.

**Quan hệ với sufficiency gate:** Hiện QueryPipeline có thể trả unsupported trước khi generator chạy. Sau vòng supplemental retrieval, với requirement định lượng được structured engine hỗ trợ, chạy synthesis trước quyết định từ chối cuối cùng: proof hợp lệ được phép giải quyết chính xác các mục missing về toán hạng/phép tính; missing về claim do caller yêu cầu, vế phi định lượng hoặc ràng buộc khác vẫn có hiệu lực. Không biến sufficiency=false thành true chỉ nhờ lexical overlap, và không cho nhánh generator cũ ghi đè kết quả invalid của một structured requirement đã nhận xử lý.

Các claim do người gọi gửi trong QueryRequest tiếp tục được xử lý bởi ClaimVerifier hiện tại; nếu bất kỳ claim bắt buộc nào không supported, vẫn từ chối như trước. Với answer do synthesis tạo, provenance riêng nằm ở metadata.synthesis để không thay đổi ngầm ý của trường claims hiện dành cho caller verification.

## 4. Hợp đồng response (cộng thêm, tương thích ngược)

Giữ nguyên các trường ở Answer, đặc biệt answer, grounding_status, evidence, pages, claims, metadata.answer_evidence_ids, metadata.selected_cells và metadata.calculation. Khi synthesis được sử dụng, bổ sung metadata.synthesis như ví dụ:

~~~json
{
  "version": 1,
  "status": "supported",
  "requirements": [{"requirement_id": "r1", "status": "supported"}],
  "claims": [{
    "claim_id": "s1",
    "requirement_id": "r1",
    "text": "Doanh thu tăng ...",
    "status": "supported",
    "evidence_ids": ["table-page-11", "table-page-35"],
    "calculation_ids": ["calc-1"]
  }],
  "facts": [{
    "fact_id": "f1",
    "value": "62849",
    "unit": "tỷ VNĐ",
    "source_refs": [{
      "evidence_id": "table-page-11",
      "document_id": "doc-1",
      "page": 11,
      "row_index": 1,
      "column_index": 2,
      "bbox": null
    }]
  }],
  "calculations": [{
    "calculation_id": "calc-1",
    "operation": "subtract",
    "operand_fact_ids": ["f1", "f2"],
    "result": "10231",
    "unit": "tỷ VNĐ",
    "validation_status": "valid"
  }]
}
~~~

Danh sách ví dụ chỉ minh họa cấu trúc; response thực phải chứa đủ facts được tham chiếu, không có dangling IDs. Metadata cũ được derive từ synthesis khi dùng đường mới, bao gồm selected_cells tương ứng cả hai bảng và các source evidence IDs đã deduplicate theo thứ tự claim. pages phản ánh các evidence thực hỗ trợ câu trả lời; không tự tạo trang. Nếu dùng generator cũ, schema cũ hợp lệ và metadata.synthesis có thể vắng mặt.

Frontend contracts.ts sẽ khai báo các kiểu tùy chọn cho metadata.synthesis. App.tsx hiển thị các kết luận cùng nút xem nguồn, bảng phép tính/toán hạng có thể mở riêng. Với source cell có bbox, PDFViewer.tsx nhận location của ô qua Evidence đã có document_id/page/bbox; nếu không có cell bbox thì highlight evidence table/page thực hiện hữu. Người dùng vẫn xem được câu trả lời cũ và evidence panel hiện tại.

## 5. Tích hợp từng bước

1. Viết unit tests cho Fact, SourceRef, phép toán và các trường hợp invalid/ambiguous. Bổ sung module backend/app/reasoning/structured_synthesis.py với API dạng synthesize(question, evidence, requirements) -> synthesis result; tách extraction, calculation và proof validation thành hàm hoặc class nhỏ.
2. Truy xuất toán hạng từ nhiều bảng mà không thay đổi hành vi chọn ô của selector cũ. Khi không chứng minh được cặp toán hạng thì trả unsupported đúng scope, không dùng shortcut lấy hai số gần nhau.
3. Gắn vào QueryPipeline sau retrieval và vòng supplemental retrieval, trước nhánh refusal cuối cùng; chỉ đi đường structured synthesis cho dạng câu hỏi được hỗ trợ. Đánh giá lại sufficiency theo proof cho các yêu cầu định lượng được hỗ trợ, không bỏ qua claim verification. Các câu visual/OCR/general text hiện có tiếp tục theo generator phù hợp. Khi synthesis nhận trách nhiệm cho một requirement nhưng không hoàn thành, không được fallback để phát sinh câu grounded không đủ proof.
4. Kết xuất câu có nhiều requirement từ các claim supported, đảm bảo không mất vế. Response adapter sinh metadata tương thích và provenance.
5. Bổ sung TypeScript contract và giao diện click-to-source; giữ API /query, lịch sử trả lời và PDF navigation.

## 6. Error handling và giới hạn

- Thiếu bảng/ô, nguồn không tồn tại, ô sai schema, số không parse được, năm sai, unit mismatch, phép chia 0 hoặc ứng viên mơ hồ: trả unsupported có mã lý do. Không ném lỗi 500 do dữ liệu evidence không hoàn chỉnh.
- Nếu query không thuộc phạm vi structured synthesis, giữ nguyên đường generator đã kiểm thử. Khi structured synthesis phát hiện câu hỏi đa vế nhưng chưa giải đủ, ưu tiên an toàn bằng refusal.
- Văn bản chỉ được coi supported dựa trên evidence cụ thể; negation/đơn vị/định lượng vẫn chịu các giới hạn heuristic hiện có. Đây chưa phải semantic entailment/NLI.
- Không đổi format của PDF, model profile, weights hay dữ liệu benchmark. Không tải model hoặc đẩy GitHub trong hạng mục này.

## 7. Chiến lược kiểm chứng và Definition of Done

Áp dụng strict TDD: test FAIL đúng lý do -> sửa tối thiểu -> test PASS -> full regression -> benchmark -> review diff -> commit implementation riêng.

Test bắt buộc:

- Growth từ một bảng vẫn trả giá trị/các ô/pages/metadata cũ như test FPT.
- Kết hợp một phép tính bảng trang 11 và một claim đoạn văn trang 51, không gọi VLM; provenance theo từng claim.
- Hai toán hạng từ hai bảng ở hai trang khác nhau (cùng metric/entity/unit) cho kết quả đúng, highlight và metadata trỏ đủ hai nguồn.
- Nhiều kết luận có nhiều phép tính, không chọn nhầm selector đầu tiên.
- Thiếu một toán hạng, lẫn metric, sai đơn vị, sai năm, mơ hồ, xung đột phủ định, chia 0 đều unsupported.
- Query đơn, câu OCR, locator, visual và request-supplied claims không regression; frontend build thành công.

Chạy python -m pytest backend/tests -q, bộ benchmark 16 câu complex-v1 ở text-only, kiểm tra page recall, token F1 và abstention so với baseline gần nhất. Mục tiêu: không thêm failed cases, page recall và abstention accuracy không thấp hơn baseline; ghi rõ bất kỳ thay đổi token F1 thay vì tuyên bố cải thiện không có dữ liệu. Chỉ commit implementation nếu regression và benchmark mục tiêu đạt; không commit PDF, weights, uploads, index, secrets, cache hoặc benchmark outputs.
