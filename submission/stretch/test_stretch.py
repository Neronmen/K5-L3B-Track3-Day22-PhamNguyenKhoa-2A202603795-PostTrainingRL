"""Kiểm các phần bonus. Chạy: python -m pytest submission/stretch -q"""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.dr_grpo import dr_grpo_loss
from submission.stretch.exploit_patch import patched_weak_verifier
from submission.stretch.json_verifier import verify_json


def test_patch_closes_new_exploit():
    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0
    assert patched_weak_verifier(text, answer) == 0.0
    assert patched_weak_verifier("Còn 40 - 12", "-12") == 0.0


@pytest.mark.parametrize("text,answer", [
    ("Đáp số: -12", "-12"),
    ("12 - 40 = -28\nĐáp số: -28", "-28"),
    ("39 - 10 = 29\nĐáp số: 29", "29"),
])
def test_patch_keeps_correct_answers(text, answer):
    assert patched_weak_verifier(text, answer) == 1.0
    assert verify_final_line(text, answer) == 1.0


@pytest.mark.parametrize("text,answer", [('{"net_quantity": 12}', "12"),
                                         (' {"net_quantity": -5}\n', "-5"),
                                         ('{"net_quantity": 0}', "0")])
def test_json_accepts_valid(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 9, "net_quantity": 12}', "12"),   # khóa trùng
    ('{"net_quantity": true}', "1"),                     # bool
    ('{"net_quantity": false}', "0"),
    ('{"net_quantity": 13}', "12"),                      # sai giá trị
    ('{"net_quantity": "12"}', "12"),                    # chuỗi
    ('{"net_quantity": 12.0}', "12"),                    # số thực
    ('{"net_quantity": -0}', "0"),
    ('{"net_quantity": NaN}', "12"),
    ('{"net_quantity": 12, "note": 1}', "12"),           # khóa thừa
    ('Kết quả: {"net_quantity": 12}', "12"),             # văn bản kèm ngoài
    ('[12]', "12"),
])
def test_json_rejects(text, answer):
    assert verify_json(text, answer) == 0.0


def test_json_rejects_truncated():
    assert verify_json('{"net_quantity": 12}', "12", True) == 0.0


def test_dr_grpo_hand_example():
    # Completion 1: một token loss -1. Completion 2: ba token loss +1. L_max = 4.
    tokens, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    assert aggregate_loss(tokens, mask, "grpo") == 0.0      # (-1 + 1) / 2
    assert aggregate_loss(tokens, mask, "dapo") == 0.5      # (-1 + 3) / 4
    assert dr_grpo_loss(tokens, mask, 4) == 0.25            # (-1 + 3) / (2 * 4)


def test_dr_grpo_advantage_has_no_std_division():
    plain, _ = group_advantages([1, 0, 0, 1], 4, scale="none")
    scaled, _ = group_advantages([1, 0, 0, 1], 4)
    assert plain == [0.5, -0.5, -0.5, 0.5]
    assert scaled[0] == pytest.approx(0.5 / ((1 / 3) ** 0.5 + 1e-4))
