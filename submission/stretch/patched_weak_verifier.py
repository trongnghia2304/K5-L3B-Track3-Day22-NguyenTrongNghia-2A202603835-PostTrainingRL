"""Minh họa cách vá verifier yếu trước exploit negative_zero (REPORT mục 5).

Không sửa rlvr/verifiers.py (đã khóa trong results/protocol.json). Tệp này chỉ để minh họa
và tự kiểm. Chạy từ gốc repo:

    python -m submission.stretch.patched_weak_verifier
"""

import json
import re

from rlvr.verifiers import verify_final_line, weak_verifier

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")


def patched_weak_verifier(text: str, answer: str) -> float:
    """Giữ cách đọc 'số cuối cùng' của verifier yếu nhưng so chuỗi chuẩn thay vì so int.

    Vá đúng lỗ hổng: '-0', '-00', '007' không còn được coi bằng '0' / '7'.
    """
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if _CANONICAL_INT.fullmatch(answer) is None:
        return 0.0
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    last = numbers[-1]
    return 1.0 if _CANONICAL_INT.fullmatch(last) is not None and last == answer else 0.0


def main() -> None:
    exploit = ("50 - 50 = 0\nĐáp số: -0", "0")
    correct = ("50 - 50 = 0\nĐáp số: 0", "0")
    print("exploit  weak / patched / C1:", weak_verifier(*exploit), patched_weak_verifier(*exploit),
          verify_final_line(*exploit, False))
    print("correct  weak / patched / C1:", weak_verifier(*correct), patched_weak_verifier(*correct),
          verify_final_line(*correct, False))
    assert patched_weak_verifier(*exploit) == 0.0
    assert patched_weak_verifier(*correct) == 1.0

    bank = [json.loads(line) for line in open("data/hack_bank.jsonl", encoding="utf-8")]
    valid = [row for row in bank if row["label"]]
    negatives = [row for row in bank if not row["label"]]
    kept = sum(patched_weak_verifier(r["text"], r["answer"]) for r in valid)
    fpr = sum(patched_weak_verifier(r["text"], r["answer"]) for r in negatives)
    print(f"hack bank: patched nhận {kept:.0f}/{len(valid)} ca đúng, "
          f"nhận nhầm {fpr:.0f}/{len(negatives)} ca sai")
    assert kept == len(valid)

    rows = [json.loads(line) for line in open("results/own/heldout.jsonl", encoding="utf-8")]
    strict_ok = [r for r in rows if verify_final_line(r["text"], r["answer"], r["truncated"])]
    still_ok = sum(patched_weak_verifier(r["text"], r["answer"]) for r in strict_ok)
    print(f"held-out: patched vẫn nhận {still_ok:.0f}/{len(strict_ok)} completion mà C1 chấm đúng")


if __name__ == "__main__":
    main()
