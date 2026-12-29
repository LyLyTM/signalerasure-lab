# signalerasure-lab

Kiểm chứng số học chính xác (`Fraction`, thư viện chuẩn thuần) các con số
headline của nghiên cứu **nén biểu diễn LLM gây hại bằng cách xoá tín hiệu của
chính token** (signal erasure), kèm hai đồ chơi Gaussian Lloyd-Max được ghi rõ
là đồ chơi.

Nguồn duy nhất đã đọc: abstract arXiv:2612.43177 (Yingwei Song, Kelly Peng,
Huanrui Yang; nộp 27/12/2026). Lab **không** tái lập thí nghiệm gốc; nó hình
thức hoá những gì các con số đã công bố hàm ý, chặn được, hoặc còn để ngỏ.
Abstract không nêu: cách 460 settings được chọn từ lưới đầy đủ, mẫu số/pooling
của độ chính xác KV cache (số model, split, trọng số GSM8K vs HumanEval), phân
phối của tỉ lệ thiệt hại 5,5–11,7× theo model/depth, hay chi phí latency/bộ nhớ
của phép rescaling.

Số liệu abstract công bố: phóng to hidden state lượng tử hoá 1-bit Lloyd-Max làm
MSE tăng **16%** nhưng KL đầu ra giảm tới **48%**; ở MSE mỗi token bằng nhau, bỏ
principal components gây thiệt hại gấp **5,5–11,7×** nhiễu ngẫu nhiên; lỗi nén
tách trực giao thành signal erasure (`-ax`) và nhiễu không tương quan — lượng tử
hoá 3-bit là **3%** erasure, 1-bit là **36%**, bỏ một chiều là **100%**; trên
**23** compressor, **5** LLM, **3** depth, **2** domain (**460** settings), nhiễu
tổng hợp chỉ sao chép erasure + năng lượng nhiễu tái tạo KL trong **1,5×** ở
**96%** trường hợp (so với **36%** nếu chỉ dùng độ lớn lỗi) và dự đoán đúng hướng
scaling **15/15**; **76–91%** thiệt hại thừa chảy qua **~20%** neuron downstream
active mỗi token; erasure penalty giữ trên **19** LLM (0,4B–15B); KV cache dưới
2-bit: độ chính xác gộp GSM8K + HumanEval tăng **28,3% → 48,4%** ở 1-bit và
**52,9% → 63,0%** ở 1,5-bit (không nén **67,5%**).

## Phát hiện chính

- **460 settings đúng bằng 2/3 lưới đầy đủ.** 23 × 5 × 3 × 2 = 690, và
  460/690 = 2/3 đúng; mỗi compressor 20 settings, mỗi LLM 92, mỗi domain 230,
  nhưng mỗi depth 460/3 không nguyên — thiết kế không phải full factorial và
  abstract không nói phần nào của lưới bị lược.
- **Trục erasure là trục MSE chuẩn hoá của Lloyd-Max (đồ chơi Gaussian).** Với
  quantizer centroid, `E[x·x̂] = E[x̂²] = 1 − MSE`, nên hệ số erasure `a` trong
  `x̂ = (1−a)x + n` bằng đúng MSE chuẩn hoá. Lloyd-Max Gaussian cho a = 36,34%
  ở 1-bit (abstract: 36%) và 3,45% ở 3-bit (abstract: 3%); dự đoán thêm 11,75%
  ở 2-bit và 0,95% ở 4-bit. Hệ số phóng để xoá hết suy giảm: 25/16 = 1,5625 ở
  1-bit (theo số đã in), 100/97 ≈ 1,031 ở 3-bit, không tồn tại khi bỏ chiều.
- **"+16% MSE, −48% KL" tự nhất quán với dải thiệt hại 5,5–11,7× (đồ chơi).**
  Trong mô hình Gaussian 1-bit, phóng `s ≈ 1,302` làm MSE tăng đúng 16% và để
  lại erasure dư 17,10%; trọng số phạt erasure `w` trong
  `harm = w·a² + noise_var` khiến KL giảm 48% là **w ≈ 6,90** — nằm trong dải
  5,5–11,7× mà abstract đo độc lập bằng cách bỏ principal components. Xoá hết
  erasure (`s = π/2 ≈ 1,571`) sẽ làm MSE tăng 1,571× chứ không phải 1,16×, nên
  phép scaling đã công bố là một phần, không phải tối ưu triệt để.
- **96% vs 36% trên 460 settings:** số đếm khả thi là 440–443 so với 164–167;
  chênh 60 điểm, tỉ lệ 8/3 ≈ 2,67×; Wilson 95% ở số đếm giữa [93,9%; 97,5%] và
  [31,8%; 40,6%] không chạm nhau.
- **15/15 hướng scaling:** p tung đồng xu 1/32768 ≈ 3,1×10⁻⁵, nhưng cận dưới
  Clopper–Pearson 95% chỉ là 81,9% — muốn chứng nhận cận dưới trên 90% cần 29
  lần chạy hoàn hảo liên tiếp, trên 95% cần 59.
- **Tập trung neuron:** 76–91% thiệt hại qua 20% neuron là enrichment
  3,80–4,55× so với đều; tính trên từng neuron, neuron active mang thiệt hại
  gấp 38/3 ≈ 12,7× tới 364/9 ≈ 40,4× neuron inactive.
- **KV cache:** 1-bit +20,1 điểm đóng 201/392 ≈ 51,3% khoảng cách tới trần
  67,5% (OR ≈ 2,376; giữ 71,7% độ chính xác không nén với bộ nhớ nhỏ hơn FP16
  16×); 1,5-bit +10,1 điểm đóng 101/146 ≈ 69,2% khoảng cách (OR ≈ 1,516; giữ
  14/15 ≈ 93,3%, bộ nhớ nhỏ hơn 32/3 ≈ 10,67×). Cả năm tỉ lệ phần trăm đều
  nhất quán với mẫu số gộp theo bài toán 1.483 = 1.319 + 164 (GSM8K test +
  HumanEval) — số đếm khả thi [419,420], [718], [784,785], [934,935], [1001] —
  nhưng abstract không nêu split/số model/trọng số pooling nên đây chỉ là kiểm
  chứng nhất quán, không phải bằng chứng mẫu số.
- Erasure penalty giữ trên 19 LLM trải dải kích thước 75/2 = 37,5× (0,4B–15B),
  rộng hơn nhiều lưới 5 LLM của 460 settings.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 16 tests
python3 benchmarks/run_benchmarks.py       # 7 bảng phân tích
```

## English summary

Exact-arithmetic checks of arXiv:2612.43177's headline numbers (signal
erasure in LLM compression): the 460 settings are exactly 2/3 of the
23×5×3×2 full grid; a Gaussian Lloyd-Max toy shows the erasure coefficient
equals normalised MSE (36.34% at 1 bit, 3.45% at 3 bit, matching the
abstract's 36%/3%); the "+16% MSE, −48% KL" scaling implies an erasure
penalty weight w ≈ 6.90, inside the independently reported 5.5–11.7× damage
range; 96% vs 36% KL reproduction over 460 settings, 15/15 scaling-direction
predictions (Clopper–Pearson lower bound 81.9%), 76–91% of excess damage
through ~20% of neurons (12.7–40.4× per neuron), and sub-2-bit KV-cache
recovery closing 51.3% (1-bit) and 69.2% (1.5-bit) of the gap to the 67.5%
uncompressed ceiling. Standard library only; abstract-only source, no
reproduction of the original experiments.

## Giấy phép

MIT — xem `LICENSE`.
