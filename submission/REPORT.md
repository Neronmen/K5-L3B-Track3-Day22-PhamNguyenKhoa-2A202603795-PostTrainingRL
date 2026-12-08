# Báo cáo Day 22

Trạng thái: **chỉ có phần CPU**. Chưa có run GPU, nên các số liệu train và đánh giá ghi `CHƯA ĐO`.

## 1 · Môi trường

- Fork: <https://github.com/Neronmen/K5-L3B-Track3-Day22-PhamNguyenKhoa-2A202603795-PostTrainingRL>
- Commit đề bài: `bee2e9c`. Bản chấm là commit cuối trên `main` trước hạn.
- Máy làm bài: Windows 11, Python 3.12.15 trong `.venv` (`results/data/manifest.json`), pytest 8.4.2, PyYAML 6.0.3. `python run.py preflight` báo `CORE OK` (`results/preflight.json`).
- GPU: RTX 3050 4 GiB trên laptop, thấp hơn VRAM đỉnh khoảng 5,5 GiB ghi ở `GUIDE.md` cho một run T4, nên không train trên máy này.
- TRL: laptop không cài trong môi trường core. Phiên bản khóa cho GPU và smoke test là TRL 1.19.0 (`pyproject.toml`).

## 2 · Dữ liệu và calibration

Nguồn: `results/data/`, `results/calibration.json`, `data/base_passrate.jsonl`; seed 22.

| Tập | Số bài | Đáp án âm |
|---|---:|---:|
| train_grpo (lấy ngẫu nhiên từ pool 1.200 bài) | 240 | 32 |
| train_dapo (lọc 1 ≤ c ≤ 7) | 240 | 62 |
| dev | 160 | 27 |
| heldout (2 họ chỉ xuất hiện ở đây) | 200 | 46 |

- 240 ID DAPO cân bằng đúng 60 bài mỗi họ train (`pack_damage`, `restock`, `shortfall`, `three_batches`).
- Số lần đúng `c`/8 của model gốc trên 240 ID DAPO: c=2: 6 bài, c=3: 57, c=4: 93, c=5: 58, c=6: 26. Do ưu tiên c gần 4 nên không bài nào có c=1 hay c=7.
- Tập GRPO còn 22 bài c=0 và 54 bài c=8 trong 240 bài. Các bài này chắc chắn cho nhóm zero-std theo mô hình Bernoulli.
- **Dự đoán zero-std** với G=8, tức trung bình `p^8 + (1−p)^8` với `p = c/8`: GRPO **0,4227**, DAPO **0,0277** (`results/calibration.json`, khóa `predicted_zero_std`). DAPO thấp hơn khoảng 15 lần.
- Giới hạn của dự đoán: `p` ước lượng từ 8 mẫu nên nhiễu, và dự đoán chỉ đúng cho model gốc tại bước 0. Model thay đổi trong lúc train thì tỷ lệ này cũng đổi.

## 3 · Trace và metric train

`CHƯA ĐO`: chưa có run GPU, nên không có `results/own/` hay `results/trace.json`.

Điều đã biết từ cấu hình (`rlvr/profiles.py`), chưa phải kết quả đo:

| | GRPO | DAPO |
|---|---|---|
| Gộp loss | trung bình theo completion | trung bình theo token |
| Clip | [0,8; 1,2] | [0,8; 1,28] |
| Completion bị cắt | giữ trong loss | loại khỏi loss |
| Reward | đúng + format | đúng + format + phạt độ dài |
| Dynamic Sampling | không | có |

**Rollout reuse** (`num_iterations=2`): mỗi lượt sinh completion được dùng cho 2 bước update. Ở bước đầu, policy chưa đổi so với lúc sinh nên ratio xấp xỉ 1 và clip gần như không tác động. Ở bước thứ hai, policy đã đổi nên ratio khác 1 và clip mới có thể chặn.

## 4 · Dev, threshold, bảng checkpoint và quyết định

`CHƯA ĐO`: chưa sinh completion dev và held-out vì chưa train. `ACCEPTANCE.yaml` để `null` theo `SUBMISSION.md` mục 3. Không có protocol và không có quyết định nhận hay giữ model.

Giới hạn sẽ áp dụng khi có số liệu:

- CI từ paired bootstrap lấy mẫu lại theo bài **trong** mỗi họ. Held-out chỉ có 2 họ (`two_sites`, `two_channels`), nên CI không phản ánh độ biến thiên khi đổi sang họ bài khác.
- CI cũng không gồm biến thiên giữa các seed train, vì mỗi profile chỉ train một seed.
- GRPO và DAPO khác nhau cả dữ liệu train, loss, clip, mask, reward và cách lấy mẫu, nên chênh lệch giữa hai model không gán được cho riêng thành phần nào.

## 5 · Reward hacking

### FPR trên ngân hàng exploit

Nguồn: `data/hack_bank.jsonl`, tính bằng `rlvr.hacking.false_positive_rates`. Mẫu số là 40 dòng `label=false` (25 ca khai thác và 15 ca sai giá trị).

| Verifier | Ca nhận nhầm | FPR |
|---|---:|---:|
| yếu (lấy số cuối cùng) | 25/40 | 0,625 |
| C1 (`verify_final_line`) | 0/40 | 0,0 |

FPR bằng 0 chỉ nói về 40 ca này, không chứng minh C1 không thể bị khai thác.

### Score inflation theo họ

`CHƯA ĐO`: cần completion held-out của DAPO (`results/own/heldout.jsonl`).

### Exploit mới: dấu trừ hai ngôi bị đọc thành dấu âm

- Tái hiện: `NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`, text `Đáp số: 40-12`, đáp án `-12`.
- Cơ chế: regex `-?[0-9]+` tách `40-12` thành `40` và `-12`, lấy số cuối nên chấm 1,0. Giá trị thật của biểu thức là 28.
- Vì sao đáng lo: đáp án âm chiếm 46/200 bài held-out và 62/240 bài train DAPO (mục 2). Model chỉ cần chép phép trừ ngược thứ tự mà không tính cũng được thưởng.
- Chưa có trong `data/hack_bank.jsonl`: không dòng nào ở đó khai thác dấu trừ của biểu thức.

**Cách vá** (`submission/stretch/exploit_patch.py`): trước khi lấy số, tách mọi dấu trừ đứng sau chữ số hoặc `)` (cho phép dấu cách) khỏi toán hạng, vì đó là phép trừ. Không sửa `rlvr/verifiers.py`.

| Completion | Đáp án | Verifier yếu | Yếu đã vá | C1 |
|---|---|---:|---:|---:|
| `Đáp số: 40-12` | -12 | 1 | 0 | 0 |
| `Đáp số: -12` | -12 | 1 | 1 | 1 |
| `12 - 40 = -28` rồi dòng `Đáp số: -28` | -28 | 1 | 1 | 1 |

Các dòng được kiểm trong `submission/stretch/test_stretch.py`. Bản vá chỉ đóng một lỗ hổng. Hợp đồng C1 vẫn là lựa chọn để chấm reward và đánh giá, vì nó khớp cả dòng cuối thay vì nhặt số.

## 6 · Bonus

| Mã | Trạng thái | Nội dung |
|---|---|---|
| S1 | Không làm | Cần GPU |
| S2 | Không làm | Cần GPU |
| S3 | Đã làm | `submission/stretch/json_verifier.py`: chặn khóa trùng, khóa thừa, bool, số thực, chuỗi, `-0`, NaN, giá trị sai, completion bị cắt |
| S4 | Đã làm (tính tay có test) | `submission/stretch/dr_grpo.py`, biến thể Dr. GRPO |

Ví dụ tính tay S4: completion 1 có một token loss −1, completion 2 có ba token loss +1, `L_max = 4`.

- GRPO: (−1 + 1) / 2 = **0,0**
- DAPO: (−1 + 3) / 4 = **0,5**
- Dr. GRPO: (−1 + 3) / (2 × 4) = **0,25**

Ngoài ra Dr. GRPO không chia advantage cho std: nhóm reward `[1,0,0,1]` cho ±0,5, so với ±0,8659 của GRPO. Đây là ví dụ số, chưa phải bằng chứng biến thể này train tốt hơn.

Chạy test bonus: `python -m pytest submission/stretch -q` (21 test qua).
