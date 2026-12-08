"""Bonus S4: cách gộp loss kiểu Dr. GRPO, so với GRPO và DAPO.

Dr. GRPO ("Understanding R1-Zero-Like Training", Liu và cộng sự, 2025) bỏ hai
nguồn thiên lệch của GRPO:
  1. không chia advantage cho std của nhóm (dùng group_advantages(scale="none"));
  2. không chia loss cho độ dài từng completion, mà chia cho một hằng số
     L_max chung, nên token của completion ngắn và dài có cùng trọng số.
"""

import math


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Trung bình theo completion của (tổng loss token được giữ / max_len)."""
    if max_len < 1 or len(per_token) != len(mask):
        raise ValueError("max_len phải dương và hai list cùng số hàng.")
    if not per_token:
        return 0.0
    totals = []
    for losses, flags in zip(per_token, mask):
        if len(losses) != len(flags) or len(losses) > max_len:
            raise ValueError("Hàng lệch độ dài hoặc dài hơn max_len.")
        totals.append(math.fsum(loss for loss, flag in zip(losses, flags) if flag))
    return math.fsum(totals) / (len(per_token) * max_len)
