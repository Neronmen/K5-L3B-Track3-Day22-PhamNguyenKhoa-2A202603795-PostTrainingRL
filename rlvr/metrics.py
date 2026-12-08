"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_name(value) -> bool:
    return isinstance(value, str) and bool(value)


def _mean(values: list) -> float:
    return math.fsum(values) / len(values)


def _check_rows(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """Kiểm schema và gom dòng theo cặp (checkpoint, id)."""
    pairs = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if not all(_is_name(row.get(key)) for key in ("checkpoint", "family", "id")):
            raise ValueError("checkpoint, family, id phải là str khác rỗng.")
        if not all(isinstance(row.get(key), bool) for key in ("greedy", "formatted", "truncated")):
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if not all(_is_int(row.get(key)) and row[key] >= 0 for key in ("sample_idx", "length")):
            raise ValueError("sample_idx và length phải là int không âm.")
        if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        pairs.setdefault((row["checkpoint"], row["id"]), []).append(row)
    for key, group in pairs.items():
        if len({row["family"] for row in group}) != 1:
            raise ValueError(f"Một ID thuộc nhiều họ: {key}")
        if len({row["sample_idx"] for row in group}) != len(group):
            raise ValueError(f"sample_idx bị trùng: {key}")
        greedy = sum(row["greedy"] for row in group)
        if greedy != 1 or len(group) == greedy:
            raise ValueError(f"Cần đúng một greedy và ít nhất một mẫu thường: {key}")
    return pairs


def _aggregate(groups: list[list[dict]], k_list) -> dict:
    """Gộp một tập ID (mỗi phần tử là toàn bộ dòng của một ID)."""
    rows = [row for group in groups for row in group]
    result = {}
    for k in k_list:
        values = []
        for group in groups:
            sampled = [row["correct"] for row in group if not row["greedy"]]
            values.append(pass_at_k(len(sampled), sum(sampled), k))
        result[f"pass_at_{k}"] = _mean(values)
    result["greedy_accuracy"] = _mean([row["correct"] for row in rows if row["greedy"]])
    result["format_rate"] = _mean([row["formatted"] for row in rows])
    result["truncation_rate"] = _mean([row["truncated"] for row in rows])
    result["mean_length"] = _mean([row["length"] for row in rows])
    return result


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not all(map(_is_int, (n, c, k))) or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần int với 1 <= k <= n và 0 <= c <= n.")
    # comb trả 0 khi n - c < k, nên pass@k = 1.
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(data, dict) for data in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    if not a or not a.keys() == b.keys() == families.keys() or not all(map(_is_name, a)):
        raise ValueError("Ba dict phải cùng tập ID str khác rỗng.")
    for value in (*a.values(), *b.values()):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            raise ValueError("a và b phải chứa số hữu hạn.")
    if not all(map(_is_name, families.values())):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters < 1 or not _is_int(seed):
        raise ValueError("iters là int dương, seed là int.")
    strata = {}
    for task_id in sorted(a, key=lambda key: (families[key], key)):
        strata.setdefault(families[task_id], []).append(a[task_id] - b[task_id])
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = []
        for deltas in strata.values():
            size = len(deltas)
            drawn.extend(deltas[rng.randrange(size)] for _ in range(size))
        means.append(_mean(drawn))
    means.sort()
    low, high = (means[math.ceil(p * iters) - 1] for p in (0.025, 0.975))
    return _mean([delta for deltas in strata.values() for delta in deltas]), low, high


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    k_list = tuple(k_list)
    if not all(_is_int(k) and k >= 1 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải gồm các int dương không trùng.")
    pairs = _check_rows(rows)
    for key, group in pairs.items():
        sampled = sum(not row["greedy"] for row in group)
        if any(k > sampled for k in k_list):
            raise ValueError(f"k lớn hơn số mẫu thường: {key}")
    result = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        groups = [pairs[key] for key in sorted(pairs) if key[0] == checkpoint]
        entry = _aggregate(groups, k_list)
        entry["by_family"] = {
            family: _aggregate([g for g in groups if g[0]["family"] == family], k_list)
            for family in sorted({group[0]["family"] for group in groups})
        }
        result[checkpoint] = entry
    return result
