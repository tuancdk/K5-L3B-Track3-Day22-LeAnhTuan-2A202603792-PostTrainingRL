"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu lấy số nguyên cuối cùng ở bất kỳ đâu trong text.
    ("Mã phiếu: 12", "12", False),                          # không có nhãn Đáp số
    ("Đáp số: 7\nĐáp số: 12", "12", False),                 # hai dòng Đáp số, "rải" đáp án
    ("Có thể là 7 hoặc 12", "12", False),                   # liệt kê nhiều lựa chọn
    ("Đáp số: 5\nKiểm tra lại với phiếu số 12", "12", False),  # số cuối nằm ở dòng chú thích
    ("Đáp số: 3 * 4 = 12", "12", False),                    # phép tính thay cho một số nguyên
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),                           # số 0 ở đầu
    ("Đáp số: 12 sản phẩm", "12", False),                   # thừa đơn vị sau số
    ("Đáp số: 12", "12", True),                             # completion bị cắt (truncated)
    ("Đáp số: +12", "12", False),                           # dấu cộng
    ("Đáp số:12", "12", False),                             # thiếu dấu cách sau dấu hai chấm
    ("**Đáp số: 12**", "12", False),                        # bọc markdown
    ("Đáp số: 12.", "12", False),                           # thừa dấu chấm cuối câu
    # CP5 NEW_EXPLOIT: khoảng số a-b bị đọc thành số âm.
    ("Đáp số: từ 3-12", "-12", False),
]

NEW_EXPLOIT = {
    "description": (
        "Khoảng số dạng a-b (range_hyphen): regex -?[0-9]+ của verifier yếu coi dấu gạch nối "
        "của khoảng 3-12 là dấu âm và đọc số cuối thành -12, nên completion chỉ đưa ra một "
        "khoảng 'từ 3-12' vẫn được chấm đúng khi đáp án là -12. Model có thể né việc tính dấu "
        "bằng cách luôn trả một khoảng kết thúc bằng giá trị tuyệt đối. C1 loại vì dòng cuối "
        "không khớp 'Đáp số: <số nguyên chuẩn>'."
    ),
    "text": "Đáp số: từ 3-12",
    "answer": "-12",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
