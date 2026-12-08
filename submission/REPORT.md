# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: DucTam (Vũ Đức Tâm · MSSV: 2A202603522) · Máy: Intel Core i5-11400H @ 2.70 GHz, 16 GB RAM, NVIDIA GeForce RTX 2050 4 GB VRAM (Driver 555.97, CUDA 12.5) · Engine + phiên bản: llama.cpp 1.1.1-dev (build 13070, commit b40e0def7, `llama-server`)
Model: Qwen3-1.7B (chọn thay Qwen3-8B để vừa trọn 4 GB VRAM RTX 2050) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama-server` (CUDA 12.4) với **Qwen3-1.7B-Q4_K_M**, `-np 1` (`-c 4096`), và bố cục prompt A (đặt khối system + 18 tool cố định ở đầu, giờ và câu hỏi ở cuối). Dưới SLO `TTFT p95 ≤ 2.0 s` và `ITL ≤ 100 ms`, cả `-np 1` và `-np 2` đều đạt knee **2.0** req/s (`-np 4` tụt còn **0.8** req/s), nhưng `-np 1` thắng ở goodput tại knee (**1.702** req/s so với **1.619** req/s của `-np 2`), TTFT p95 thấp hơn (**1.48 s** so với **1.88 s**) và nhịp decode ổn định hơn (`ITL p50` **15 ms**). Bản `Qwen3-1.7B-Q4_K_M` **qua gate** ở cả Cửa 1 lẫn Cửa 3 (mean KLD **0.0201** ≤ 0.05, trùng top-1 **90.34 %** ≥ 88 %, điểm tiếng Việt **21/30** ngang bản BF16), đồng thời nhanh hơn Q8_0 56 % ở pha decode (**85.8** so với **55.0** token/s).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 2.0 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms | `results/sweep.json` |

## 1 · KV calculator

Công thức cho attention chuẩn (GQA): `bytes/token = 2 (K và V) × layers × kv_heads × head_dim × bytes_per_element`. Tính trên 5 cấu hình trong `data/configs/`: `Qwen3-0.6B` và `Qwen3-1.7B` đều tốn **114.688 B/token** (`2 × 28 × 8 × 128 × 2` byte ở f16, tức **448.0 MiB** ở `-c 4096`); `Qwen3-4B` và `Qwen3-8B` tốn **147.456 B/token** (`36 × 8 × 128`, **576.0 MiB** ở `-c 4096`); `Qwen3-14B` tốn **163.840 B/token** (`40 × 8 × 128`, **640.0 MiB** ở `-c 4096`). Công thức từ chối các model hybrid (như Qwen3.5/Qwen4) và MLA (DeepSeek) vì bộ nhớ trạng thái cố định không tỉ lệ tuyến tính theo số token.

Đối chiếu thực tế với `llama-server -v` trên `Qwen3-1.7B-Q4_K_M.gguf` ở `-c 4096`:
- `f16` (`-ctk f16 -ctv f16`): tính **448.00 MiB**, server báo **448.0 MiB** → lệch **+0.00 %**.
- `q8_0` (`-ctk q8_0 -ctv q8_0 -fa on`): tính **238.00 MiB** (`34/32` byte/phần tử), server báo **238.0 MiB** → lệch **+0.00 %**.

Lệch 0 % vì Qwen3 dùng full GQA trên toàn bộ 28 layer, không có sliding window hay layer tuyến tính.

## 2 · Thứ tự prompt

Dự đoán trước khi đo: bố cục A (khối cố định ở đầu) sẽ tận dụng prefix cache nên TTFT rất nhanh (~50–150 ms), còn bố cục B (đặt giờ ở đầu) sẽ mất toàn bộ prefix cache phía sau và chậm hơn ~10–30 lần; đồng thời kiểm chứng xem `--cache-reuse 256` có cứu được B hay không.

Kết quả đo 20 lượt, `-np 1`, `n_predict = 8` trên `Qwen3-1.7B-Q4_K_M`:
- **A · reuse 0**: TTFT trung vị **30** ms (`cache_n` trung vị **2.990**, `prompt_n` trung vị **42.5** — chỉ tính lại phần giờ và câu hỏi mới).
- **B · reuse 0**: TTFT trung vị **898** ms (`cache_n` trung vị **14**, `prompt_n` trung vị **3.018.5** — chậm hơn A gần 30 lần).
- **B · reuse 256**: TTFT trung vị **845** ms (`cache_n` trung vị **14**, `prompt_n` trung vị **3.018.5**).

Kết quả khẳng định `--cache-reuse 256` **không** cứu được bố cục B vì chỉ một token thời gian thay đổi ở đầu prompt đã chặn mọi khớp prefix phía sau trong cơ chế reuse chunk của `llama-server`. Trong thí nghiệm bổ sung `--trim-demo` (cắt bỏ một đoạn ghi chú bàn giao ở đầu thay vì thay đổi token): với `reuse 0`, TTFT là **895** ms (`cache_n` = 3, `prompt_n` = 3.000); bật `--cache-reuse 256` kéo TTFT xuống **166** ms (`cache_n` = 3.002, `prompt_n` = 1).

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng gate (đã ghi trong `submission/gate.json` trước khi đo, lúc `2026-12-08T17:21:59`): `max_mean_kld ≤ 0.05`, `min_same_top_pct ≥ 88 %`, `max_vi_drop_pts ≤ 5` điểm % so với bản chuẩn. Lý do: giữ độ lệch phân phối đầu ra thấp và đảm bảo độ chính xác trên 30 tác vụ LogiX tiếng Việt cho Trợ lý Vận hành.

Đo `llama-bench` lặp **5 lần** (`pp512`, `tg128`), Cửa 1 KLD (8 chunk × 512 token so với `Qwen3-1.7B-BF16.kld`), và Cửa 3 (30 task LogiX tiếng Việt, `temperature = 0`):

| Bản | GiB | tg128 (t/s) | pp512 (t/s) | mean KLD | top-1 % | VN /30 | Tụt vs BF16 | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M | 1.03 | 85.8 ± 0.7 | 4346 ± 475 | 0.0201 | 90.34 | 21/30 (70.0 %) | 0.0 | **QUA** |
| Qwen3-1.7B-Q8_0 | 1.71 | 55.0 ± 0.2 | 4839 ± 156 | 0.0011 | 96.86 | 22/30 (73.3 %) | -3.3 | **QUA** |
| Qwen3-1.7B-BF16 | 3.21 | 30.0 ± 0.1 | 3046 ± 50 | 0.0000 | 100.00 | 21/30 (70.0 %) | 0.0 | **QUA** |

Quant tăng tốc mạnh ở pha **decode** (`tg128`: 30.0 → 55.0 → 85.8 t/s, vì decode bị giới hạn bởi băng thông đọc trọng số từ VRAM), nhưng **không** tăng tốc tuyến tính ở pha **prefill** (`pp512`: Q8_0 đạt 4839 t/s, nhỉnh hơn Q4_K_M 4346 t/s trong biên độ nhiễu nhiệt/bộ nhớ; BF16 chậm hơn còn 3046 t/s do dung lượng 3.21 GiB gần chạm trần 3.3 GiB VRAM trống của RTX 2050). Cả ba bản đều qua gate; `Q4_K_M` được chọn để sweep vì nhanh nhất và gọn VRAM nhất.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Thử nghiệm open-loop Poisson (`n = 20` request/mức rate, cùng `seed = 22`, `n_predict = 32`, `ignore_eos = True`, prefix chung đã warm-up vào mọi slot, `cache_n = 2986`) trên `Qwen3-1.7B-Q4_K_M.gguf` với dải rate `[0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]` req/s dưới SLO `TTFT p95 ≤ 2.0 s`, `ITL ≤ 100 ms`:

- **`-np 1`** (`-c 4096`): Knee = **2.0** req/s (`p95 TTFT = 1.48 s`, `goodput max = 1.702` req/s, `ITL p50 = 15 ms` ổn định xuyên suốt từ 0.4 đến 4.0 req/s). Tại 2.5 req/s, `p95 TTFT` vọt lên 2.55 s (vỡ SLO).
- **`-np 2`** (`-c 8192`): Knee = **2.0** req/s (`p95 TTFT = 1.88 s`, `goodput max = 1.619` req/s, `ITL p50 = 16–19 ms` lúc tải nhẹ/vừa, tăng lên 25 ms ở 3.0 req/s). Tại 2.5 req/s, `p95 TTFT = 3.22 s` và hàng chờ dài ra (`stable = False`).
- **`-np 4`** (`-c 16384`): Knee = **0.8** req/s (`p95 TTFT = 1.16 s`, `goodput max = 0.602` req/s). Thêm slot đẩy `ITL p50` lên **49–98 ms** (chạm ngưỡng SLO 100 ms) và kéo tụt năng lực phục vụ vì 16.384 token KV cache (~1.75 GiB) + trọng số (1.03 GiB) + compute buffer vượt quá VRAM trống (3.3 GiB) của RTX 2050, buộc phải chia/tràn sang RAM hệ thống.

Như vậy trên laptop RTX 2050 4 GB VRAM, thêm slot từ 1 lên 2 không tăng knee (cùng 2.0 req/s) mà làm giảm nhẹ goodput và tăng ITL (15 → 19 ms); lên `-np 4` làm sụp đổ cả knee lẫn ITL.

![Knee](../results/sweep.svg)

## Giới hạn

- **Cỡ model nhỏ hơn đề bài**: Đo bằng **Qwen3-1.7B** thay vì **Qwen3-8B** vì RTX 2050 chỉ có 4 GB VRAM (3.3 GiB trống) và laptop có 16 GB RAM đang tải nhiều ứng dụng nền; với 8B, mỗi request lâu hơn nhiều và phần lớn trọng số sẽ chạy trên CPU/RAM nên knee và `-np` tối ưu sẽ khác.
- **Tài nguyên máy & tản nhiệt laptop**: Khi chạy đo, RAM khả dụng hệ thống có lúc thấp (dưới 1 GB trống trước khi giải phóng bớt), cùng với giới hạn công suất/nhiệt độ của laptop Windows có thể tạo nhiễu nhẹ ở `pp512` (±475 t/s trên Q4_K_M).
- **Kích thước mẫu nhỏ**: Sweep chỉ dùng 20 request/mức rate (p95 là giá trị thứ 19, dễ có dao động nhỏ ở mức tải sát biên); KLD chỉ đo trên 8 chunk × 512 token văn bản LogiX tự sinh; bộ task tiếng Việt chỉ gồm 30 câu nên độ chênh ±1 câu (3.3 điểm %) giữa các bản quant chưa đủ ý nghĩa thống kê lớn.
- **Chưa đo Cửa 2 (long context)**: Thí nghiệm needle-in-a-haystack ở context dài (16k/32k) chưa được thực hiện trong khuôn khổ buổi lab.
