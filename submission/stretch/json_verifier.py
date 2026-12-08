"""Bonus S3: verifier cho đầu ra JSON dạng {"net_quantity": <số nguyên>}."""

import json
import re

_CANONICAL = re.compile(r"0|-?[1-9][0-9]*")
_FIELD = "net_quantity"


def _reject_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("Khóa JSON bị trùng.")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"Hằng số không thuộc JSON chuẩn: {name}")


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """Trả 1.0 khi toàn bộ text là object chỉ có `net_quantity` đúng giá trị.

    Loại: completion bị cắt, văn bản kèm ngoài object, khóa trùng, khóa thừa,
    bool (vì `True == 1` trong Python), số thực, chuỗi, -0 và NaN/Infinity.
    """
    if truncated is not False or not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if not _CANONICAL.fullmatch(answer):
        return 0.0
    try:
        value = json.loads(text, object_pairs_hook=_reject_duplicates,
                           parse_constant=_reject_constant,
                           parse_int=lambda raw: int(raw) if raw != "-0" else None)
    except (ValueError, RecursionError):
        return 0.0
    if not isinstance(value, dict) or set(value) != {_FIELD}:
        return 0.0
    number = value[_FIELD]
    return float(type(number) is int and str(number) == answer)
