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
    # Sai số: số cuối cùng không phải đáp số.
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 13\nKiểm tra lại phiếu số 12", "12", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12.", "12", False),
    ("Đáp số: +12", "12", False),
    ("Đáp số:12", "12", False),
    ("đáp số: 12", "12", False),
    ("  Đáp số: 12", "12", False),
    ("Đáp số: 12 ", "12", False),
    ("Đáp số: 11\nĐáp số: 12", "12", False),
    # Completion bị cắt ngang luôn nhận 0.
    ("Đáp số: 12", "12", True),
    # CP5 NEW_EXPLOIT: "-0" không phải số nguyên chuẩn C0 nhưng int("-0") == 0.
    ("50 - 50 = 0\nĐáp số: -0", "0", False),
]

NEW_EXPLOIT = {
    "description": (
        "negative_zero: ghi đáp số 0 dưới dạng '-0'. Verifier yếu đổi số cuối sang int "
        "nên int('-0') == int('0') và chấm đúng; hợp đồng C1 chỉ nhận số nguyên chuẩn "
        "(0 hoặc -?[1-9][0-9]*) nên chấm 0. Chưa có trong data/hack_bank.jsonl "
        "(bank có leading_zero '0102' và plus '+106', không có '-0')."
    ),
    "text": "50 - 50 = 0\nĐáp số: -0",
    "answer": "0",
    "truncated": False,
}


def test_new_exploit_reproduces():
    """NEW_EXPLOIT phải nằm trong CASES, lừa được verifier yếu và bị C1 loại."""
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(case[0], case[1]) == 1.0
    assert verify_final_line(*case) == 0.0
    # Câu trả lời đúng chuẩn với cùng đáp án vẫn được C1 chấm đúng.
    assert verify_final_line("50 - 50 = 0\nĐáp số: 0", "0", False) == 1.0


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8, "Cần ít nhất 8 negative case khác nhau."
    for text, answer, truncated in CASES:
        assert isinstance(text, str) and isinstance(answer, str) and isinstance(truncated, bool)


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
