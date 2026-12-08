"""Split tasks and calibrate offline group sampling."""

import copy
import json
import math

from .prompting import prompt_hash

_DIGITS = "0123456789"
_SPACES = " \t\n\r\f\v"
_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def _tokenize(expr: str) -> list[tuple[str, object]]:
    """Tách expr thành token ("num", int), ("op", "+-*"), ("(", None), (")", None)."""
    tokens: list[tuple[str, object]] = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch in _SPACES:
            i += 1
            continue
        # Dấu âm một ngôi: chỉ hợp lệ ở vị trí cần toán hạng và liền trước một literal.
        expect_operand = not tokens or tokens[-1][0] in ("op", "(")
        if ch in _DIGITS or (ch == "-" and expect_operand):
            start = i
            if ch == "-":
                i += 1
                if i >= n or expr[i] not in _DIGITS:
                    raise ValueError(f"Dấu âm phải liền trước literal tại vị trí {start}.")
            while i < n and expr[i] in _DIGITS:
                i += 1
            tokens.append(("num", int(expr[start:i])))
            continue
        if ch in "+-*":
            tokens.append(("op", ch))
        elif ch == "(":
            tokens.append(("(", None))
        elif ch == ")":
            tokens.append((")", None))
        else:
            raise ValueError(f"Ký tự không hợp lệ {ch!r} tại vị trí {i}.")
        i += 1
    return tokens


class _Parser:
    """Recursive descent: expr := term (('+'|'-') term)*; term := factor ('*' factor)*."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else (None, None)

    def take(self):
        token = self.peek()
        if token[0] is None:
            raise ValueError("Biểu thức kết thúc sớm.")
        self.pos += 1
        return token

    def parse(self):
        if not self.tokens:
            raise ValueError("Biểu thức rỗng.")
        tree = self.expr()
        if self.pos != len(self.tokens):
            raise ValueError("Thừa token sau biểu thức.")
        return tree

    def expr(self):
        tree = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.take()[1]
            tree = (op, tree, self.term())
        return tree

    def term(self):
        tree = self.factor()
        while self.peek() == ("op", "*"):
            self.take()
            tree = ("*", tree, self.factor())
        return tree

    def factor(self):
        kind, value = self.take()
        if kind == "num":
            return value
        if kind == "(":
            tree = self.expr()
            if self.take()[0] != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            return tree
        raise ValueError("Cần một toán hạng.")


def _canonical(tree) -> str:
    if isinstance(tree, int):
        return str(tree)
    op, left, right = tree
    left_s, right_s = _canonical(left), _canonical(right)
    if op in "+*" and right_s < left_s:
        left_s, right_s = right_s, left_s
    return f"({left_s}{op}{right_s})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    return _canonical(_Parser(_tokenize(expr)).parse())


def _validate_task_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    if not _nonempty_str(row.get("id")) or not _nonempty_str(row.get("family")):
        raise ValueError("id và family phải là str khác rỗng.")
    if not isinstance(row.get("expr"), str):
        raise ValueError(f"expr phải là str: {row['id']}")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not all(
        isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str)
        for m in prompt
    ):
        raise ValueError(f"prompt phải là danh sách message: {row['id']}")
    if row.get("split") not in _SPLITS:
        raise ValueError(f"split không hợp lệ: {row['id']}")


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if isinstance(heldout_families, str) or not all(isinstance(f, str) for f in heldout_families):
        raise ValueError("heldout_families phải là tập tên họ (str).")
    heldout = set(heldout_families)
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách dict.")

    prepared = []
    for row in rows:
        _validate_task_row(row)
        if row["family"] in heldout:
            split = "heldout"
        elif row["split"] in ("train_pool", "dev"):
            split = row["split"]
        else:
            raise ValueError(f"Họ {row['family']!r} không phải họ held-out nhưng có split heldout.")
        fingerprint = expr_fingerprint(row["expr"])
        canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append(((row["id"], _SPLIT_PRIORITY[split], canonical_json),
                         split, fingerprint, prompt_hash(row["prompt"]), row))

    result: dict[str, list[dict]] = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_fps = set(), set(), set()
    for _, split, fingerprint, p_hash, row in sorted(prepared, key=lambda item: item[0]):
        if row["id"] in seen_ids or p_hash in seen_prompts or fingerprint in seen_fps:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(p_hash)
        seen_fps.add(fingerprint)
        result[split].append(copy.deepcopy(row))
    return result


def _validate_prob_args(p, G) -> None:
    if not (isinstance(p, (int, float)) and not isinstance(p, bool)):
        raise ValueError("p phải là số thực.")
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải nằm trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    _validate_prob_args(p, G)
    if G == 1 or p == 0 or p == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _validate_passrates(passrates) -> dict[str, dict]:
    """Kiểm từng dòng passrate, trả dict id -> dòng. Sai miền hoặc trùng id gây ValueError."""
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là danh sách dict.")
    by_id: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        if not _nonempty_str(row.get("id")) or not _nonempty_str(row.get("family")):
            raise ValueError("id và family phải là str khác rỗng.")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c phải là int trong [0, 8]: {row['id']}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n phải bằng 8: {row['id']}")
        if row["id"] in by_id:
            raise ValueError(f"ID trùng: {row['id']}")
        by_id[row["id"]] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("lo, hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    by_id = _validate_passrates(passrates)

    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    positions = {family: 0 for family in queues}
    selected: list[str] = []
    while len(selected) < n:
        for family in sorted(queues):
            if positions[family] < len(queues[family]):
                selected.append(queues[family][positions[family]])
                positions[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _validate_passrates(passrates)
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if not isinstance(ids, (list, tuple)) or not all(isinstance(i, str) for i in ids):
        raise ValueError("ids phải là danh sách str.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có ID lặp.")
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"ID không có trong passrates: {missing[:5]}")
    if not ids:
        return 0.0
    return math.fsum(zero_std_prob(by_id[i]["c"] / 8, G) for i in ids) / len(ids)
