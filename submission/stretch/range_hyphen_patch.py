"""Minh họa cách vá exploit range_hyphen (REPORT mục 5). Không thay rlvr/verifiers.py đã khóa.

Exploit: weak_verifier dùng regex -?[0-9]+, nên trong "Đáp số: từ 3-12" dấu gạch nối của khoảng
3-12 bị đọc thành dấu âm và số cuối thành -12. Vá: chỉ coi '-' là dấu âm khi nó không đứng ngay
sau một chữ số. Chạy: python submission/stretch/range_hyphen_patch.py
"""

import re

_NUMBER = re.compile(r"(?:(?<![0-9])-)?[0-9]+")


def weak_verifier_patched(text: str, answer: str) -> float:
    numbers = _NUMBER.findall(text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from rlvr.verifiers import verify_final_line, weak_verifier

    exploit = ("Đáp số: từ 3-12", "-12")
    assert weak_verifier(*exploit) == 1.0, "Exploit tái hiện trên verifier yếu gốc."
    assert weak_verifier_patched(*exploit) == 0.0, "Bản vá chặn exploit."
    # Câu trả lời đúng vẫn được chấm đúng, kể cả số âm và phép trừ ở các dòng trước.
    for text, answer in (("Đáp số: -12", "-12"), ("48 - 72 = -24\nĐáp số: -24", "-24"),
                         ("39 - 10 = 29\nĐáp số: 29", "29")):
        assert weak_verifier_patched(text, answer) == 1.0
        assert verify_final_line(text, answer) == 1.0
    print("range_hyphen patch OK")
