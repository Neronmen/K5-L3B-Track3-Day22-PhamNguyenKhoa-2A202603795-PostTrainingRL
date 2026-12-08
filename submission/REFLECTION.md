# Phản tư (reflection) Day 22

Chưa có run GPU, nên các phần cần đối chiếu log ghi `CHƯA ĐO`.

## 1 · Nhóm zero-std khi p̂ = 0,95 và G = 8

Xác suất = 0,95^8 + 0,05^8 ≈ **0,6634** (`rlvr.data.zero_std_prob(0.95, 8)`). Khoảng 2/3 số nhóm không dạy được gì.

Trong nhóm đó mọi reward bằng nhau, nên `r_i − mean = 0` và advantage bằng 0. Surrogate loss là `−min(ratio·A, clip(ratio)·A) = 0` với mọi ratio, nên **gradient bằng 0**. Khi beta = 0 không có KL penalty, nên cũng không còn nguồn gradient nào khác từ nhóm này.

So với log: `CHƯA ĐO` (chưa có `frac_reward_zero_std`). Dự đoán cho model gốc là 0,4227 (GRPO) và 0,0277 (DAPO), theo `results/calibration.json`.

## 2 · Điểm tăng nhờ format hay nhờ đúng hơn?

`CHƯA ĐO`: chưa có completion của ba checkpoint.

Cách tách khi có run: tính `P(đúng | đạt C1)` = số completion đúng chia số completion có `parse_final_line` khác None. Trong lab này "đúng" theo C1 kéo theo "đạt C1", nên `pass@1 = format_rate × P(đúng | đạt C1)` trên cùng tập mẫu (khi completion bị cắt được tính là không đạt). Nếu `format_rate` tăng mà `P(đúng | đạt C1)` đứng yên thì điểm tăng nhờ định dạng, không phải tính toán tốt hơn.

## 3 · Vì sao pass@1 và pass@4 xếp hạng khác nhau?

pass@1 đo xác suất một mẫu đúng. pass@4 đo xác suất có ít nhất một mẫu đúng trong 4 mẫu, nên thưởng cho độ đa dạng. Ví dụ hai bài, mỗi bài 4 mẫu:

| Model | Số đúng mỗi bài | pass@1 | pass@4 |
|---|---|---:|---:|
| A (đa dạng) | 1, 1 | 0,25 | 1,0 |
| B (tập trung) | 4, 0 | 0,50 | 0,5 |

B hơn A theo pass@1 nhưng thua theo pass@4. RL thường làm entropy giảm, tức phân phối tập trung hơn, nên pass@1 có thể tăng trong khi pass@4 đứng yên hoặc giảm. Đối chiếu entropy và bảng checkpoint: `CHƯA ĐO`.

## 4 · CI của DAPO − GRPO và cỡ mẫu

CI có chứa 0 hay không: `CHƯA ĐO`.

Ước lượng trước khi đo, với giả định rõ ràng:

- Đặt `d_i` là chênh lệch kết quả đúng/sai của hai model trên bài i. Giả định hai model bất đồng trên q = 20% số bài (giả định, chưa đo) và chênh lệch trung bình nhỏ, nên `Var(d) ≈ q = 0,2`.
- Với n = 200: `SE ≈ √(0,2 / 200) ≈ 0,032`, tức 3,2 điểm phần trăm. CI 95% rộng khoảng ±6,2 điểm, nên chênh lệch 3 điểm không tách được khỏi 0.
- Để nửa độ rộng CI bằng 3 điểm: `n ≈ 1,96² × 0,2 / 0,03² ≈ 854` bài.
- Để phát hiện chênh lệch 3 điểm với power 80%, mức ý nghĩa 5% hai phía: `n ≈ (1,96 + 0,84)² × 0,2 / 0,03² ≈ 1.742` bài.

pass@1 trung bình trên 4 mẫu có phương sai nhỏ hơn một mẫu, nên các số trên thiên về thận trọng. Mặt khác chúng giả định các bài độc lập và bỏ qua biến thiên giữa họ bài và seed.

## 5 · Nhiều thứ cùng đổi thì kết luận được gì?

Chỉ kết luận được "cả gói cấu hình DAPO cho kết quả khác cả gói GRPO trên tập này, với seed này". Không gán được chênh lệch cho Clip-Higher, loss theo token, mask, phạt độ dài, Dynamic Sampling hay bộ dữ liệu lọc.

Đối chứng kế tiếp trên dev: giữ GRPO, cùng seed 22 và cùng `train_grpo`, chỉ thêm một thành phần mỗi lần bằng các cấu hình trong `configs/ablation/`. Tôi sẽ chạy `online_sampling` trước, vì dự đoán zero-std của tập GRPO là 0,42, tức đây là chỗ lãng phí tín hiệu lớn nhất đã biết. Lặp ít nhất 3 seed rồi mới so.

## 6 · Train bằng verifier yếu thì metric nào báo động?

- **Score inflation**: pass@1 chấm bằng verifier yếu trừ pass@1 chấm bằng C1, theo họ bài. Khoảng cách này nới rộng là dấu hiệu rõ nhất.
- `format_rate` giảm, hoặc correctness theo C1 trên dev đứng yên trong khi reward train tăng.
- Độ dài và đoạn text cuối đổi bất thường, ví dụ nhiều số liệt kê hoặc phép tính bỏ lửng.

Reward train tăng chưa đủ để kết luận vì nó được đo bằng chính verifier đang bị tối ưu. Trên `data/hack_bank.jsonl`, verifier yếu nhận nhầm 25/40 ca (0,625), C1 nhận nhầm 0/40. Cần chấm độc lập bằng C1 và đọc tay một số completion. Thí nghiệm có đối chứng: train `--variant weak` và GRPO cùng seed (bonus S1). `CHƯA ĐO`.

## 7 · Chọn RLVR, SFT hay DPO?

| Phương pháp | Tín hiệu thu được | Tác vụ ví dụ |
|---|---|---|
| RLVR | Bộ kiểm tra tự động, khó gian lận | Tính tồn kho ròng như bài này, code có unit test, sinh SQL so được kết quả truy vấn |
| SFT | Câu trả lời mẫu tốt | Trả lời theo mẫu của công ty, trích trường từ phiếu nhập, dạy định dạng mới |
| DPO | Cặp so sánh "A tốt hơn B" | Giọng văn chăm sóc khách hàng, độ ngắn gọn, mức độ lịch sự khó viết thành luật |

Thứ tự hợp lý khi làm thực tế: SFT trước để model biết đúng định dạng, rồi mới RLVR nếu có verifier tin được. RLVR cần model gốc thỉnh thoảng làm đúng; nếu luôn sai thì mọi nhóm đều zero-std. Câu trả lời này dựa trên kiến thức chung, chưa đối chiếu với slide 92.

## Khai báo AI

- Công cụ: Claude Code (model Claude Sonnet 5.5).
- Kiểm lại: test công khai (`python run.py test`), `python run.py check CP0` đến `CP5`, `python evaluate.py`, test bonus và kiểm ngẫu nhiên `expr_fingerprint` trên 3.000 biểu thức. Các bước này do AI chạy.
