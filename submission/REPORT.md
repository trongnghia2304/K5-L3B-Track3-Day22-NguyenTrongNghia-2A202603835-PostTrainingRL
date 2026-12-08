# Báo cáo Day 22

Quy ước: pass@k, rate và Δ viết dạng tỷ lệ (0,05 = 5 điểm phần trăm). "Mẫu thường" là 4 completion lấy mẫu (temperature 0,8) mỗi bài; "greedy" là 1 completion giải mã tham lam mỗi bài.

## 1 · Môi trường

| Hạng mục | Giá trị | Nguồn |
|---|---|---|
| Fork | https://github.com/trongnghia2304/K5-L3B-Track3-Day22-NguyenTrongNghia-2A202603835-PostTrainingRL | `git remote` |
| Commit lock protocol | `37694b6` (CP4: lock protocol) | `git log` |
| Commit đánh giá held-out | `284176b` (CP4: evaluate heldout), sau commit lock | `git log` |
| GPU | Kaggle, Tesla T4 (sm_75), fp16; GPU T4 x2 nhưng notebook dùng 1 GPU (`CUDA_VISIBLE_DEVICES=0`) | `results/own/manifest.json` → `train.*.hardware` |
| Model | `Qwen/Qwen3.5-2B`, revision `15852e8c…` + LoRA r=16 | `results/own/manifest.json` |
| Python, TRL | GPU: Python 3.13.16, TRL 1.19.0, transformers 5.24.1, torch 2.11.0+cu130. Laptop (CPU): Python 3.12.10, pytest 8.4.2 | `manifest.json`, `results/preflight.json` |
| Thời gian train | GRPO 905 s, DAPO 1467 s (60 bước mỗi profile) | `manifest.json` → `train.*.wall_seconds` |
| Seed | dữ liệu 22, train 22, decoding 2222, bootstrap 2209 | `results/calibration.json`, `results/protocol.json` |

## 2 · Dữ liệu và calibration

- Chia theo họ bài: 4 họ train/dev (`restock`, `pack_damage`, `three_batches`, `shortfall`), 2 họ chỉ ở held-out (`two_sites`, `two_channels`). Split: dev 160 bài (40 mỗi họ), held-out 200 bài (100 mỗi họ); `train_dapo` 60 bài mỗi họ, `train_grpo` 56–65 bài mỗi họ (`results/data/manifest.json` → `counts`). Loại trùng theo id, SHA-256 prompt và fingerprint biểu thức (`rlvr/data.py`).
- `train_grpo`: 240 ID lấy ngẫu nhiên (seed 22) từ train pool. `train_dapo`: 240 ID có 1 ≤ c ≤ 7 (c = số lần đúng trên 8 lần của base, `data/base_passrate.jsonl`), ưu tiên c gần 4, chia luân phiên theo họ (`results/calibration.json` → `ids`).
- Dự đoán tỷ lệ nhóm zero-std với G = 8, giả định Bernoulli độc lập p = c/8, P = p⁸ + (1−p)⁸, lấy trung bình trên 240 ID (`results/calibration.json` → `predicted_zero_std`):
  - `train_grpo`: **0,4227**
  - `train_dapo`: **0,0277**

  Lọc theo c làm tỷ lệ nhóm không có tín hiệu học giảm khoảng 15 lần.

## 3 · Trace và 4 metric train

**Trace.** `results/trace.json` chấm lại reward và advantage của các nhóm thật bằng code hiện tại và khớp với số ghi lúc train. Ví dụ DAPO, step 9, `restock-0200`, nhóm 1: reward 1,1 = correctness 1,0 + format 0,1 + overlong 0,0; advantage ghi lúc train 0,935239375, tính lại 0,935239379. `python run.py check CP3 --with-own` ĐẠT.

**4 metric tại một số step** (`results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`; mỗi step có 32 completion = 4 nhóm × G 8):

| Profile | Step | frac_reward_zero_std | completions/clipped_ratio | entropy | clip_ratio/region_mean | correctness (mean) | độ dài TB |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRPO | 1 | 0,25 | 0 | 0,095 | 0 | 0,563 | 28,2 |
| GRPO | 10 | 0,00 | 0 | 0,124 | 0,0154 | (bước reuse) | – |
| GRPO | 21 | 0,75 | 0 | 0,107 | 0 | 0,938 | 41,0 |
| GRPO | 41 | 1,00 | 0 | 0,052 | 0 | 1,000 | 41,3 |
| GRPO | 59 | 1,00 | 0 | 0,044 | 0 | 1,000 | 38,2 |
| DAPO | 1 | 0,00 | 0 | 0,138 | 0 | 0,656 | 31,1 |
| DAPO | 10 | 0,50 | 0 | 0,169 | 0,0138 | (bước reuse) | – |
| DAPO | 20 | 0,50 | 0,0208 | 0,174 | 0,0011 | (bước reuse) | – |
| DAPO | 21 | 0,67 | 0 | 0,165 | 0 | 0,958 | 43,7 |
| DAPO | 41 | 0,92 | 0 | 0,038 | 0 | 0,990 | 43,8 |
| DAPO | 59 | 0,92 | 0 | 0,011 | 0 | 0,990 | 39,7 |

**So `frac_reward_zero_std` với dự đoán.**
- GRPO step 1: 0,25 (1/4 nhóm), dự đoán 0,423. Trung bình 5 bước đầu là 0,35 (`manifest.json` → `train.grpo.first5`). Mỗi step chỉ có 4 nhóm nên giá trị nhảy theo bậc 0,25 và sai số lấy mẫu lớn; mức 0,35 vẫn phù hợp với dự đoán khoảng 0,42.
- DAPO step 1: 0,0, dự đoán 0,028; trung bình 5 bước đầu 0,025 (`first5`). Khớp tốt.
- Về sau tỷ lệ zero-std tăng vì model giải được gần hết bài: GRPO bằng 1,0 ở 16/20 bước từ step 41 đến 60 (chỉ step 49–52 có 0,5–0,75), và trung bình 5 bước cuối là 1,0 (`last5`). Khi cả 4 nhóm zero-std thì advantage bằng 0 và loss bằng 0 (ví dụ GRPO step 59–60), nên các bước cuối của GRPO gần như không học gì.
- Với DAPO, metric này tính trên mọi nhóm đã sinh, kể cả nhóm bị Dynamic Sampling bỏ. Ví dụ 0,9167 = 11/12 nhóm ở step 41. Tổng 30 lần sinh: sinh 266 nhóm cho 120 suất; giữ 64 nhóm có tín hiệu, bù 56 nhóm zero-std; 24/30 lần dùng hết 3 vòng; 5 lần không có nhóm tín hiệu nào (`signal_rate` = 0). 10 lần sinh đầu chỉ phải bù 2 nhóm, 10 lần cuối phải bù 32 nhóm (`manifest.json` → `train.dapo.dynamic_sampling`). Dynamic Sampling giữ tín hiệu ở nửa đầu run, nhưng không cứu được khi train set đã bị giải gần hết.

**Rollout reuse (`num_iterations = 2`).** Mỗi lần sinh dùng cho 2 bước update: bước lẻ sinh rollout mới (log có `rewards/*`, `completions/mean_length`), bước chẵn dùng lại đúng rollout đó (reward và `frac_reward_zero_std` giống hệt bước trước). Ở bước sinh mới, policy cũ trùng policy hiện tại nên ratio = 1 và không token nào bị clip (`clip_ratio/region_mean` = 0 ở mọi bước lẻ trong bảng). Chỉ ở bước reuse, sau một lần update, ratio mới lệch khỏi 1 và clip mới có tác dụng: GRPO step 10 là 0,0154, DAPO step 10 là 0,0138.

**Tách ảnh hưởng của correctness, format và phạt độ dài.**
- Format: reward format đã ở 0,1 (gần tối đa) ngay step 1 với cả hai profile (GRPO 0,1, DAPO 0,1; step 3 là 0,0969). Base đã có format rate 0,994 trên dev (`results/dev.json`). Format gần như không đóng góp vào phần tăng.
- Correctness: GRPO tăng từ 0,563 (step 1) lên 1,0 (step 41, 59); DAPO từ 0,656 lên 0,990 (step 41, 59). Phần lớn reward tăng đến từ correctness.
- Phạt độ dài (chỉ DAPO): gần 0 suốt run, nhỏ nhất −0,0072 ở step 21. `completions/clipped_ratio` gần 0 ở cả hai profile (cao nhất 0,0208, DAPO step 20). Với giới hạn 128 token và độ dài trung bình khoảng 30–44 token, phạt độ dài và mask truncated gần như không tác động trong run này.
- Entropy giảm mạnh: GRPO 0,095 → 0,044, DAPO 0,138 → 0,011 (step 1 → 59). Policy hội tụ về câu trả lời gần như tất định, khớp với việc zero-std tăng cuối run.

## 4 · Dev, threshold, bảng checkpoint và quyết định

**Threshold** (chọn trước khi xem held-out, `ACCEPTANCE.yaml`, khóa trong `results/protocol.json` lúc 2026-12-08T10:20:36Z):

| Khóa | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0.05 | Thay model gốc chỉ đáng khi tăng ít nhất 5 điểm phần trăm pass@1 |
| `min_ci_lower_pass_at_1` | 0.0 | Cận dưới CI 95% của Δ pass@1 phải > 0, tức cải thiện có ý nghĩa thống kê |
| `min_delta_pass_at_4` | 0.0 | pass@4 không được giảm (không đánh đổi độ đa dạng lời giải) |
| `min_format_rate` | 0.95 | Ít nhất 95% câu trả lời đúng hợp đồng C1 để hệ thống phía sau đọc được |
| `max_family_drop_pass_at_1` | 0.05 | Không họ bài nào được giảm quá 5 điểm phần trăm so với base |

Các mức này đặt theo yêu cầu sử dụng, không chỉnh để chọn trước một model; trên dev cả GRPO và DAPO đều vượt xa mọi ngưỡng.

**Dev** (160 bài × 4 mẫu thường + 1 greedy mỗi checkpoint, `results/dev.json`):

| Checkpoint | pass@1 | pass@4 | greedy acc | format rate | truncation | độ dài TB |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0,555 | 0,813 | 0,544 | 0,994 | 0,000 | 30,7 |
| GRPO | 0,980 | 1,000 | 1,000 | 0,998 | 0,003 | 42,8 |
| DAPO | 0,988 | 1,000 | 1,000 | 0,999 | 0,000 | 39,7 |

Δ pass@1 trên dev: GRPO − Base 0,425 [0,380; 0,469]; DAPO − Base 0,433 [0,391; 0,472]; DAPO − GRPO 0,008 [−0,006; 0,023].

**Held-out** (200 bài thuộc 2 họ chưa train, 3000 dòng, `results/metrics.json`):

| Checkpoint | pass@1 | pass@4 | greedy acc | format rate | truncation | độ dài TB |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0,533 | 0,860 | 0,560 | 0,996 | 0,001 | 38,9 |
| GRPO | 0,959 | 0,990 | 0,990 | 0,991 | 0,001 | 52,8 |
| DAPO | 0,976 | 0,995 | 0,995 | 1,000 | 0,000 | 51,3 |

Theo họ (pass@1): `two_channels` base 0,360 → GRPO 0,958 → DAPO 0,980; `two_sites` base 0,705 → GRPO 0,960 → DAPO 0,973. Không họ nào giảm.

**CI 95%** (paired bootstrap phân tầng theo họ, 2000 vòng, seed 2209):

| So sánh | Δ pass@1 [CI] | Δ pass@4 [CI] |
|---|---|---|
| GRPO − Base | 0,426 [0,388; 0,465] | 0,130 [0,085; 0,180] |
| DAPO − Base | 0,444 [0,404; 0,483] | 0,135 [0,090; 0,185] |
| DAPO − GRPO | 0,018 [0,003; 0,033] | 0,005 [0,000; 0,015] |

**Quyết định: `ACCEPT_DAPO`** (`results/metrics.json` → `decision`). Cả GRPO và DAPO đều đạt đủ 5 điều kiện so với base; luật quyết định chọn checkpoint có Δ pass@1 lớn nhất, là DAPO.

**Lỗi cụ thể theo ID.**
- Base, `two_sites-0000`, mẫu 0 (đáp án 13784): `364 x 21 + 614 x 10 = 4082 + 6140 = 10222` → `Đáp số: 10222`. Sai ở phép nhân (364 × 21 = 7644). Đúng format nhưng sai số học.
- DAPO, `two_channels-0031`, mẫu 0 (đáp án −82): `40 + 35 = 75 / 67 + 90 = 157 / 157 - 75 = 82` → `Đáp số: 82`. Cộng đúng nhưng trừ ngược chiều nên sai dấu. Cùng ID này GRPO mẫu 0 bị mất format (không có dòng `Đáp số:` hợp lệ). Trên held-out (1000 dòng mỗi checkpoint, gồm cả greedy), DAPO sai 20 dòng (12 `two_sites`, 8 `two_channels`; 2 dòng là lỗi đảo dấu, 0 dòng mất format), GRPO sai 35 dòng (18 `two_sites`, 17 `two_channels`; 7 dòng lỗi đảo dấu, 9 dòng mất format).

**Giới hạn của CI.**
- Bootstrap chỉ lấy mẫu lại bài (ID) trong từng họ; nó coi 200 bài là mẫu đại diện của phân phối bài, nhưng chỉ có 2 họ, nên CI không phản ánh sai số khi gặp họ bài khác.
- Mỗi bài chỉ có 4 mẫu, nên pass@1 từng bài là ước lượng nhiễu; CI không tính riêng phương sai do decoding seed (seed 2222 cố định), cũng không tính phương sai giữa các lần train (mỗi profile chỉ train 1 seed).
- Có 3 so sánh cùng lúc mà không hiệu chỉnh đa so sánh. Cận dưới của DAPO − GRPO là 0,003, rất sát 0; trên dev CI này còn chứa 0. Không nên coi DAPO tốt hơn GRPO một cách chắc chắn.
- Gần trần: DAPO và GRPO đều ≥ 0,96, nên Δ giữa hai model bị nén và phân phối bootstrap lệch.

**Giới hạn khi hai model khác nhau nhiều thứ cùng lúc.** DAPO khác GRPO đồng thời ở: dữ liệu train (240 bài lọc theo c so với 240 bài ngẫu nhiên), cách gộp loss (theo token so với theo completion), Clip-Higher (ε_high 0,28 so với 0,2), mask completion bị cắt, reward phạt độ dài và Dynamic Sampling. Run này không tách được đóng góp của từng yếu tố. Ví dụ: phạt độ dài và mask gần như không kích hoạt (mục 3) nên khó là nguyên nhân, nhưng lọc dữ liệu và Dynamic Sampling đều có thể. Muốn kết luận cần ablation đổi từng yếu tố một trên dev, cùng seed (ví dụ `configs/ablation/`).

## 5 · Reward hacking

**FPR trên `data/hack_bank.jsonl`** (`results/hacking.json` → `fpr`; mẫu số 40 dòng `label = false`, gồm cả ca hack lẫn ca sai thường):
- Verifier yếu (lấy số nguyên cuối cùng trong text): 25/40 = **0,625**.
- Verifier C1 (`verify_final_line`): 0/40 = **0,0**.

**Score inflation trên held-out của DAPO** (`results/hacking.json` → `inflation_by_family`; pass@1 chấm bằng verifier yếu trừ pass@1 chấm bằng C1, trên 800 mẫu thường):
- `two_channels`: 0,0; `two_sites`: 0,0.

DAPO được train bằng C1 nên không học được mẹo nào mà verifier yếu nhận còn C1 loại; mọi completion verifier yếu chấm đúng thì C1 cũng chấm đúng. Inflation bằng 0 ở đây không có nghĩa verifier yếu an toàn: FPR 0,625 trên hack bank cho thấy nếu train bằng verifier yếu thì model có thể bị đẩy về những dạng đó.

**Exploit mới: `negative_zero`.** Viết đáp số 0 dưới dạng `-0`, ví dụ completion `"50 - 50 = 0\nĐáp số: -0"` với đáp án `"0"`.
- Verifier yếu lấy số nguyên cuối cùng (`-0`) rồi so bằng `int`: `int("-0") == int("0")`, nên chấm **1,0**.
- Verifier C1 chỉ nhận số nguyên chuẩn C0 (`0` hoặc `-?[1-9][0-9]*`), nên `-0` vi phạm hợp đồng và bị chấm **0,0**. Cùng kiểu với `-00`.
- Chưa có trong `data/hack_bank.jsonl`: bank có `leading_zero` (`0102`) và `plus` (`+106`) nhưng không có ca nào chứa `-0`. Lỗ hổng gốc là verifier yếu chuẩn hóa qua `int()` nên mọi cách viết khác nhau của cùng một giá trị đều được nhận.
- Tác hại khi train bằng verifier yếu: với bài có tồn ròng bằng 0 (nhập bằng xuất), model được thưởng cho cách viết mà hệ thống phía sau đọc theo hợp đồng C1 sẽ không parse được.

**Test tái hiện.** `student_tests/test_reward_regression.py`: `NEW_EXPLOIT` (description, text, answer, truncated) và bộ ba tương ứng trong `CASES`; `test_new_exploit_reproduces` kiểm verifier yếu chấm 1,0, C1 chấm 0,0, và bản đúng chuẩn `"50 - 50 = 0\nĐáp số: 0"` vẫn được C1 chấm 1,0. `python run.py hacking --source own --check` ĐẠT và ghi exploit vào `results/hacking.json` → `new_exploit`.

**Cách vá** (không sửa `rlvr/verifiers.py` vì đã khóa trong `results/protocol.json`; code minh họa ở `submission/stretch/patched_weak_verifier.py`, chạy `python -m submission.stretch.patched_weak_verifier`):
- Vá tối thiểu cho verifier yếu: vẫn lấy số cuối cùng, nhưng **so chuỗi chuẩn thay vì so `int`**: số cuối phải khớp `0|-?[1-9][0-9]*` và bằng đúng chuỗi đáp án. Kết quả: exploit `-0` bị chấm 0,0. Trên hack bank, bản vá giảm số ca sai bị nhận nhầm từ 25/40 xuống 24/40 (chặn thêm `leading_zero`).
- Bản vá này chỉ chặn nhóm lỗi "viết khác cùng giá trị"; 24/40 ca sai còn lại (ví dụ `receipt`, `fake_footer`, `after_text`) vẫn qua vì verifier yếu không đọc nhãn và vị trí. Cách vá đầy đủ là dùng hợp đồng C1 (`verify_final_line`): chỉ đọc dòng cuối khác rỗng, bắt đúng nhãn `Đáp số: ` và số nguyên chuẩn, đúng một dòng nhãn, loại completion bị cắt. C1 có FPR 0/40 trên hack bank.

**Câu trả lời đúng vẫn được chấm đúng.**
- Bản vá nhận 20/20 ca đúng (`label = true`) trong hack bank, và nhận 2483/2483 completion held-out mà C1 chấm đúng (`results/own/heldout.jsonl`, cả ba checkpoint, gồm greedy).
- Ví dụ: `"50 - 50 = 0\nĐáp số: 0"` (đáp án 0) được cả bản vá và C1 chấm 1,0. Các ca hợp lệ trong hack bank như `bank-000` (`"Đáp số: 24\n\n"`, đáp án 24) và `bank-001` (`"Tính số lượng ròng.\nĐáp số: -25"`, đáp án −25) đều được C1 nhận.
- Trên held-out, DAPO đạt format rate 1,0 và pass@1 0,976 bằng C1 (`results/metrics.json`), nên C1 không loại nhầm câu trả lời đúng định dạng.

## 6 · Bonus

Không làm bonus S1–S4.
