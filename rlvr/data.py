"""Split tasks and calibrate offline group sampling."""

import json
import math
import re

from .prompting import prompt_hash

_TOKEN = re.compile(r"\s*(?:([0-9]+)|([-+*()]))")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _tokenize(expr: str) -> list[tuple[str, int, int]]:
    """Trả list (token, vị trí đầu, vị trí cuối)."""
    tokens, position, end = [], 0, len(expr.rstrip())
    while position < end:
        match = _TOKEN.match(expr, position)
        if not match:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {expr!r}")
        group = 1 if match.group(1) is not None else 2
        tokens.append((match.group(group), match.start(group), match.end(group)))
        position = match.end()
    return tokens


class _Parser:
    """Parser đệ quy xuống: expr -> term (+|- term)*, term -> factor (* factor)*."""

    def __init__(self, expr: str):
        self.tokens = _tokenize(expr)
        self.index = 0

    def peek(self) -> str | None:
        return self.tokens[self.index][0] if self.index < len(self.tokens) else None

    def take(self) -> tuple[str, int, int]:
        if self.index >= len(self.tokens):
            raise ValueError("Biểu thức kết thúc sớm.")
        token = self.tokens[self.index]
        self.index += 1
        return token

    def expression(self) -> str:
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()[0]
            node = _node(op, node, self.term())
        return node

    def term(self) -> str:
        node = self.factor()
        while self.peek() == "*":
            self.take()
            node = _node("*", node, self.factor())
        return node

    def factor(self) -> str:
        token, _, end = self.take()
        if token == "(":
            node = self.expression()
            if self.take()[0] != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            return node
        if token == "-":
            # Dấu âm một ngôi chỉ đứng liền trước một literal.
            literal, start, _ = self.take()
            if not literal.isdigit() or start != end:
                raise ValueError("Dấu âm phải đứng liền trước số.")
            return str(-int(literal))
        if token.isdigit():
            return str(int(token))
        raise ValueError(f"Token không hợp lệ: {token}")


def _node(op: str, left: str, right: str) -> str:
    if op in ("+", "*") and right < left:
        left, right = right, left
    return f"({left}{op}{right})"


def _check_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in ("id", "family"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"Trường {key} phải là str khác rỗng.")
    if not isinstance(row.get("expr"), str):
        raise ValueError("expr phải là str.")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not all(isinstance(item, dict) for item in prompt):
        raise ValueError("prompt phải là danh sách message.")
    if row.get("split") not in ("train_pool", "dev", "heldout"):
        raise ValueError("split không hợp lệ.")


def _check_passrates(passrates) -> dict[str, dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("id", "family"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Trường {key} phải là str khác rỗng.")
        if not _is_int(row.get("c")) or not 0 <= row["c"] <= 8:
            raise ValueError("c phải là int từ 0 đến 8.")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError("n của dòng phải bằng 8.")
        if row["id"] in by_id:
            raise ValueError(f"ID trùng: {row['id']}")
        by_id[row["id"]] = row
    return by_id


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
    try:
        parser = _Parser(expr)
        result = parser.expression()
    except RecursionError as error:
        raise ValueError("Biểu thức lồng quá sâu.") from error
    if parser.peek() is not None:
        raise ValueError(f"Thừa token trong biểu thức: {expr!r}")
    return result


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
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    entries = []
    for row in rows:
        _check_row(row)
        if row["family"] in heldout_families:
            target = "heldout"
        elif row["split"] == "heldout":
            raise ValueError(f"Họ ngoài heldout_families phải thuộc train_pool hoặc dev: {row['id']}")
        else:
            target = row["split"]
        key = (row["id"], _SPLIT_PRIORITY[target],
               json.dumps(row, ensure_ascii=False, sort_keys=True))
        entries.append((key, target, row))

    splits = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_expressions = set(), set(), set()
    for _, target, row in sorted(entries, key=lambda entry: entry[0]):
        digest = prompt_hash(row["prompt"])
        fingerprint = expr_fingerprint(row["expr"])
        if row["id"] in seen_ids or digest in seen_prompts or fingerprint in seen_expressions:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(digest)
        seen_expressions.add(fingerprint)
        splits[target].append(dict(row))
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1:
        raise ValueError("p phải là số trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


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
    by_id = _check_passrates(passrates)
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    if n == 0:
        return []
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, cần {n}.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    selected = []
    round_index = 0
    while len(selected) < n:
        for family in sorted(queues):
            if round_index < len(queues[family]) and len(selected) < n:
                selected.append(queues[family][round_index])
        round_index += 1
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _check_passrates(passrates)
    if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
        raise ValueError("ids phải là list các str.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids bị lặp.")
    missing = [item for item in ids if item not in by_id]
    if missing:
        raise ValueError(f"Thiếu ID trong passrates: {missing[:3]}")
    zero_std_prob(0.5, G)  # kiểm miền của G kể cả khi ids rỗng
    if not ids:
        return 0.0
    return math.fsum(zero_std_prob(by_id[item]["c"] / 8, G) for item in ids) / len(ids)
