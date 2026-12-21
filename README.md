# robustcv-lab

Phòng thí nghiệm số học chính xác cho **cross-validation bền vững dưới
nhiễu covariate** (robust cross-validation under covariate
perturbations): CV thường chỉ chấm trên dữ liệu sạch nên có thể chọn
mô hình sụp khi đầu vào bị nhiễu/tấn công; SRCV nhiễu covariate
validation theo luật ngẫu nhiên, DACV lấy residual xấu nhất, EACV lấy
trung bình hai đầu mút khoảng dự đoán, AACV cộng hiệu chỉnh luật sai
số — theo Deqi Zheng, Xiaoyang Xu và Yuhong Yang, *Robust
Cross-Validation for Regression under Covariate Perturbations*
([arXiv:2612.26949](https://arxiv.org/abs/2612.26949), nộp 16/12/2026).

Toàn bộ chỉ dùng thư viện chuẩn Python. Analogue hữu hạn tự dựng: mỗi
ứng viên tại covariate sạch `x` được tóm tắt bằng khoảng dự đoán
`[m, M]` trên tập tấn công `A(x)` — tâm `c = (M+m)/2`, bán kính
`rho = (M-m)/2`, lỗi tâm `theta = f(x) - c` — nên risk đối kháng bình
phương là `(|theta| + rho)^2` chính xác (phương trình (5) của bài
báo). Ứng viên là quần thể hữu hạn các atom
`(prob, theta, rho, clean_err, sens)`; nhiễu `xi` và nhiễu covariate
`delta` là luật hữu hạn; mọi risk/score quần thể và xác suất chọn mô
hình ở mẫu validation nhỏ là `Fraction` chính xác bằng liệt kê vector
đếm. Float chỉ dùng cho bisection bán kính lật, hiệu chỉnh Chebyshev
và Monte Carlo Gaussian quy mô bài báo.

## Phạm vi đọc bài báo

Đã đọc abstract và toàn văn HTML Mục 1–5: loss bền vững (Định nghĩa
1), SRCV (1), DACV (2), ví dụ tuyến tính lồng nhau Mục 4.1 (risk giới
hạn `beta2^2` so `beta2^2 r^2`, DACV lật tại `r ≈ 0,678` khi
`(beta1, beta2, sigma) = (1, 1, 0,5)`, SRCV lật gần `sqrt(3)`, EACV/
AACV lật tại `r = 1`), phân rã tâm–bán kính (5), EACV (6)–(7), score
quần thể Mệnh đề 1 (8)–(9), cận risk Mệnh đề 2–3, tỉ số sắc Định lý 3
(13), Ví dụ 1–2, AACV (16) và hai hiệu chỉnh biết luật sai số Mục 5.2
(Gaussian–Hermite/Chebyshev (18)–(20), biến đổi nghịch đảo (21)).
Chưa đọc Mục 6–9 đầy đủ (chứng chỉ risk, hướng dẫn chọn tiêu chí, mô
phỏng/nhà máy điện) và phụ lục; bảng 9 là analogue quần thể của ý
tưởng chứng chỉ Mục 6.1, không tái lập số liệu mô phỏng của bài báo.

## Cài đặt và chạy

```bash
python3 -m unittest discover -s tests        # 26 test, ~0,3 giây
python3 benchmarks/bench_robustcv.py         # 15 bảng, ~5 giây
```

Không cần cài đặt; `pyproject.toml` chỉ để đóng gói.

## Nội dung chính (`robustcv_lab/core.py`)

- `Cand` — risk sạch, risk đối kháng `R = E[(|theta|+rho)^2]`,
  `Q = E[theta^2+rho^2]` (đích EACV), `Gamma = 2E[rho|theta|]` (tương
  tác EACV bỏ qua), `Pi = 2E[rho(|theta+xi|-|theta|)]` (phạt nhiễu
  DACV), `T = R + Pi` (đích DACV), risk SRCV, năng lượng
  `(Q^theta, Q^rho)`. Đẳng thức `R = Q + Gamma` và Mệnh đề 1 kiểm
  chứng tuyệt đối bằng liệt kê.
- `nested_cands` / `nested_states` — analogue rời rạc của ví dụ Mục
  4.1: `f = X1 + b·X2 + gamma·X3`, `X2, X3 ∈ {-1, 1}`, tấn công
  `|delta| ≤ r` chỉ trên `X2`; mô hình rút gọn `f1 = X1`, mô hình đầy
  đủ `f2 = X1 + b·X2`; `gamma > 0` là biến bỏ sót chung.
- `example_cands` — Ví dụ 1–2 Mục 4.3 với tham số hữu tỉ (Ví dụ 2
  nguyên văn số của bài báo).
- `obs_scores` / `selection_probs` / `paired_var` — score từng quan
  sát (clean/SRCV/DACV/EACV/AACV) và xác suất chọn từng ứng viên
  chính xác theo `n2` (hòa chia đều), kèm excess risk kỳ vọng.
- `nested_switches` — bán kính lật quần thể của từng tiêu chí.
- `psi_cheb` / `psi_moments` — hiệu chỉnh AACV kiểu Chebyshev (18)
  với nhiễu hai điểm (mô-men chẵn khử nhiễu không chệch đệ quy), so
  plug-in `|Y-c|` và soft-threshold.
- `linear_rho` / `linear_srcv_var` — hình học tấn công box so L2.
- `certify_gap` — cận dưới chứng chỉ `R_j - R_k ≥ (Q_j - Q_k) -
  Gamma_k`, và bản năng lượng `Gamma_k ≤ 2·sqrt(Q_k^rho·Q_k^theta)`.
- `mc_nested` — Monte Carlo Gaussian `n1 = n2 = 200`, OLS thật, AACV
  dùng `psi = |theta|` oracle (ghi rõ là oracle).

## Phát hiện chính (analogue hữu hạn, số chính xác trừ MC)

- **Đẳng thức then chốt**: plug-in AACV với `psi = |Y-c|` trùng
  *tuyệt đối* DACV từng quan sát — DACV chính là AACV với ước lượng
  `|theta|` ngây thơ nhất; `psi = |theta|` thật thì đích quần thể
  trùng risk đối kháng tuyệt đối. EACV là trung bình hai residual đầu
  mút, DACV là max của chúng (bảng 1, 3).
- **Bán kính lật nested** (`b = 1, sigma = 1/2`): oracle/EACV/AACV
  lật tại `r = 1`, SRCV (delta đều) tại `sqrt(3) ≈ 1,732`, DACV tại
  `(sqrt(5)-1)/2 ≈ 0,618` với nhiễu hai điểm và `0,678` với nhiễu
  Gaussian — khớp số `0,678` của bài báo; clean CV không bao giờ lật.
  Sigma tăng gấp đôi thì DACV lật sớm hơn hẳn (`0,414` tại
  `sigma = 1`, `0,236` tại `sigma = 2`) trong khi oracle/EACV đứng
  yên: phạt nhiễu `Pi` tỉ lệ `E|xi|`, không phải phương sai (bảng 2,
  14: nhiễu thưa cùng phương sai `1/4` nhưng `E|xi|` giảm
  `0,5 → 0,05` làm `Pi` giảm `0,80 → 0,08`).
- **Không nhất quán nhìn thấy ở mẫu hữu hạn**: tại `r = 4/5` (oracle
  là mô hình đầy đủ), `P(DACV chọn đúng)` *giảm* theo `n2`:
  `0,500 → 0,250 → 0,312 → 0,145 → 0,073` (`n2 = 1, 2, 4, 8, 12`),
  excess risk kỳ vọng tăng `0,180 → 0,334`; EACV đi ngược lại
  `0,500 → 0,927`. Tại `r = 6/5` clean CV chọn sai với xác suất
  `511/512` ở `n2 = 8` và tiến tới 1 (bảng 5).
- **Bỏ sót biến chung**: `gamma = 1/4` thì oracle lật tại `0,781`,
  DACV tại `0,618` (sớm), EACV tại `1,000` (muộn) — hai tiêu chí trực
  tiếp sai ở hai phía đối nhau, chỉ AACV đúng; MC Gaussian xác nhận
  (`r = 0,7`: DACV đúng `0,235`, EACV `1,000`, AACV `0,960`;
  `r = 0,9`: DACV `0,998`, EACV `0,077`, AACV `0,875`). Lưu ý artefact
  nhiễu hai điểm: `gamma ≥ sigma` thì `Pi = 0` tuyệt đối nên DACV
  trùng oracle — Gaussian không có vùng chết này (bảng 7, 15).
- **Tỉ số sắc Định lý 3 đạt được**: EACV — oracle hằng `theta = 1`
  (`R = Q = 1`) thua ứng viên `theta = rho = 70/99` có `Q = 0,9999`
  nhưng `R = 1,9998`; DACV — `T_oracle/R* = 1 + 2·sqrt(u)` tuyệt đối
  tại mọi `u` lưới (bảng 4). Ví dụ 1–2 tái lập nguyên văn hướng sai
  của từng tiêu chí, Ví dụ 2 cả hai cùng sai (`R = (1; 36/25)`,
  `Q = (1; 18/25)`, `T = (3; 48/25)` với nhiễu hai điểm `±1`).
- **Hiệu chỉnh psi là đánh đổi bias–phương sai thật**: Chebyshev
  `J = 0..4` (`sigma = 1/2, B = 3/2`) bias tại `theta = 0` giảm
  `0,955 → 0,106` nhưng phương sai tại `theta = 1/2` nổ
  `0 → 8,936`; plug-in bias đúng `sigma` tại `theta = 0`, phương sai
  `0,25`; soft-threshold không chệch tại 0 nhưng bias `-0,5` tại
  `theta = 1`. Không `J` nào thắng mọi `theta` (bảng 8).
- **Chứng chỉ**: cận `Q`-gap trừ `Gamma` của phía thắng là *chặt
  tuyệt đối* khi phía thua có `rho = 0`; độ lỏng chỉ đến từ cận năng
  lượng khi phía thắng dị thể (lỏng `0,5625` trong ví dụ hai atom) và
  từ bất định mẫu hữu hạn — khớp nhận xét bài báo rằng chứng chỉ im
  lặng ngay cả khi chọn đúng `>98%` (bảng 9).
- **Họ ứng viên lớn dần**: `K = 2 → 16` tại `n2 = 12`,
  `P(chọn oracle)` của DACV rơi `0,927 → 0,194`, EACV
  `1,000 → 0,613`; excess risk DACV đứng ~`0,13` không giảm theo
  `n2` (bảng 10). Sai số training không cứu DACV: `E[T_full] > 1` tại
  mọi `n1` kể cả `64` (giới hạn `1,44`) dù `E[R_full]` đã xuống
  `0,726` (bảng 11).
- **Hình học tấn công**: cùng `||beta||_2 = 1`, hệ số dày 16 chiều
  có `rho_box` gấp 4 lần hệ số thưa (`2,0` so `0,5` tại `r = 1/2`)
  trong khi `rho_L2` bằng nhau và phương sai SRCV box-đều bằng nhau
  — box phạt độ dày, L2/SRCV thì không (bảng 12). Ứng viên phi tuyến
  `z^2` có clean risk `0` nhưng risk đối kháng `1`: clean CV chọn nó,
  mọi tiêu chí bền vững loại nó (bảng 13).
- **MC quy mô bài báo** (`n1 = n2 = 200`, 400 reps): DACV đúng
  `0,998` tại `r = 0,5`, `0,492` tại `r = 0,678`, `0,020` tại
  `r = 0,8`; EACV/AACV giữ `≥0,98` tới `r = 0,8`; ngay tại điểm lật
  `r = 1` AACV oracle-psi đúng `0,708` so EACV `0,525` — hiệu chỉnh
  tương tác có giá trị nhất đúng quanh biên (bảng 15).

## Giới hạn

Analogue tự dựng, không phải tái lập mô phỏng của bài báo: covariate
rời rạc hai điểm thay Gaussian, nhiễu hai điểm thay Gaussian (vùng
chết `Pi = 0` khi `|theta| ≥ sigma` là artefact đã ghi rõ), ứng viên
cố định thay thủ tục fit trên training (trừ bảng 11/MC), AACV trong
MC dùng psi oracle. Mục 6–9 và phụ lục chưa đọc; chứng chỉ mẫu hữu
hạn, AACV biến đổi nghịch đảo (21) và họ ứng viên tăng dần theo
`log K` là hướng v0.2.

## English summary

Exact finite analogue of robust cross-validation under covariate
perturbations (Zheng, Xu & Yang, arXiv:2612.26949, Sections 1–5 read).
Candidates are finite populations of center/radius atoms, so clean,
stochastic (SRCV), worst-case (DACV), endpoint-averaged (EACV) and
aligned (AACV) population scores and small-sample selection
probabilities are exact `Fraction`s. Plug-in AACV is identically DACV;
in the nested-linear analogue DACV flips at `r = 0.618` (two-point
noise; `0.678` Gaussian, matching the paper) versus oracle/EACV/AACV
at `1` and SRCV at `sqrt(3)`, and its correct-selection probability
*decreases* with validation size. Under a shared omitted covariate
DACV and EACV fail on opposite sides of the switch while AACV
recovers it; Theorem 3's sharp ratios `2` and `1 + 2 sqrt(u)` are
attained exactly; the Chebyshev correction trades bias at
`theta = 0` against exploding variance. Standard library only:
26 tests, 15 benchmark tables.
