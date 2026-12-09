# Nhận xét phương pháp RAID-CF

Đối chiếu paper `latex/sigconf.tex` (§3.3, §4.4–4.5) với code (`main.py`, `utils/MRS_test.py`, `models/ItemRS.py`, `models/mDiffusion_graph.py`).

Giả thuyết của phương pháp: item đã xếp hạng cao và có đủ modality bị đẩy lên một phần do "trông đẹp" (được mô tả tốt), chứ không hẳn do hợp với user. Muốn khử thiên kiến thì phải hạ các item đang xếp quá cao xuống, và mức hạ dựa trên điểm hấp dẫn theo nội dung σ(y_i).

Cấu hình: debias_mode=subtract, gamma_mode=group, G=10, K_g=20, λ_cf=1, Ks=[5, 10, 20, 50].

Công thức:
- `ŷ = y_mat − λ_cf · γ_{g(u),i} · σ(y_i)`
- `γ = max(0, ȳ_{g,i} − ȳ_{g,(K_g+1)})`

---

## Các điểm trong danh sách ban đầu

### 1. "Với λ=1, debias không đổi được tập top-K": rút lại phần chính, còn một lỗi câu chữ

- **Phần rút lại.** Ở mức từng user, tập top-K vẫn thay đổi: 4% / 8% / 12% / 21% với K = 5 / 10 / 20 / 50. Item mới vào danh sách là item đứng kế tiếp trong danh sách của chính user đó. Điều này đúng với giả thuyết: hạ các item bị thổi phồng để item kế tiếp đi lên.
- **Phần vẫn đúng.** Xét theo điểm trung bình của group, item đang nằm trong top-K_g không bao giờ tụt xuống dưới ngưỡng, vì mức trừ là `γ·σ < γ`. Hệ quả là tập top-K của group không đổi khi K ≥ K_g.
- **Cần sửa.** Câu "the score drop needed to push it out of the list" (sigconf.tex dòng 668) mô tả sai. `γ` đúng là khoảng cách tới ngưỡng, nhưng mức trừ thực tế chỉ bằng `σ` nhân khoảng cách đó, tức là nhỏ hơn. Chỉ cần sửa câu chữ.

### 2. Phép trừ được áp ngay trong lúc train: giữ, mức ảnh hưởng chưa đo

Code train và inference trên cùng một điểm đã trừ (`main.py:339-340`, `MRS_test.py:58-59`).

**Điều chắc chắn (từ code).** Mục tiêu train là xếp item đã tương tác lên trên item chưa tương tác, theo lịch sử vốn có thiên kiến. Vì phép trừ nằm trong chính điểm được fit, loss không có số hạng nào thưởng cho việc giữ phép trừ, mà chỉ có lợi khi phép trừ yếu đi. Có hai đường để làm yếu nó:
- Qua σ: xem điểm 3, chưa xác nhận được là đường này đang xảy ra.
- Qua điểm matching u·i: tăng u·i của item positive ở đầu danh sách để bù phần bị trừ. Vì `γ` được tính lại mỗi epoch từ chính u·i (`main.py:444-468`), u·i tăng thì epoch sau `γ` cũng lớn hơn.

**So với baseline multiply.** Baseline train trên `rel·σ` (`main.py:331-333`) nhưng inference trên `(rel−c)·σ` (`MRS_test.py:63`). Phần hiệu chỉnh chỉ có lúc inference, nên mục tiêu train không chống lại nó.

**Chưa đo.** Mô hình thực tế bù được bao nhiêu. Có thể ít, nhờ regularization và việc `γ` thay đổi mỗi epoch.

**Thí nghiệm phân định.** Thêm biến thể "train bằng luật factual, chỉ áp phép trừ rank-aware lúc inference". Chạy cùng seed trên cả 3 dataset, so độ dịch top-K, `fair_incomplete`/`f_fair` và recall với bản hiện tại.
- Code chưa có flag cho biến thể này: `main.py:487` chỉ tính group margin khi `debias_mode=subtract`, còn `main.py:631` bỏ qua `test_debias_mode` khi train bằng `multiply`.
- Dạng factual cụ thể sẽ chốt khi viết code.
- Biến thể này cũng tự động không cho phép trừ chạm vào σ lúc train, nên kết quả trả lời luôn câu hỏi ở điểm 3. Tuy vậy, nếu biến thể tốt hơn thì chưa tách được là nhờ đường σ hay đường u·i.

**Không tính là lỗi phương pháp.** Việc gọi là TIE và việc eq:debiased không suy ra được từ eq:tie là vấn đề viết paper (xem "Ghi chú cho paper").

### 3. σ trên TikTok sụp về gần 0: hiện tượng chắc chắn, nguyên nhân chưa rõ

**Hiện tượng (đã đo).** Chấm lại σ cho toàn bộ item bằng ItemRS đã train, ở mọi seed còn checkpoint, cả checkpoint cuối (ep299) và checkpoint best:

| Dataset | Seed đo được | Median σ | Ghi chú |
|---|---|---|---|
| TikTok | 8 (thiếu 2, 3) | 2e-13 đến 4e-5 | max ≤ 0.08; ở 7/8 seed không item nào có σ > 0.01 |
| Baby | 8 (seed 0, 1 không đọc được) | 0.47–0.69 ở 6 seed; ~0.02 ở seed 2, 9 | |
| Allrecipes | 10 | 0.04–0.51 | |

Lúc khởi tạo (cùng feature), median σ ≈ 0.49, tức trên TikTok σ đã đi từ khoảng 0.5 xuống sát 0 trong lúc train.

Hệ quả chắc chắn: trên TikTok, khoản trừ `γ·σ ≈ 0`, module debias coi như tắt. Mọi khác biệt so với MoDiCF trên TikTok đến từ phần retrieval/completion. Ablation trên TikTok phải ghi rõ điều này.

**Nguyên nhân: chưa xác định.**
- *Giả thuyết ban đầu.* `pos_sig` và `neg_sig` không được detach (`main.py:325-326`) và đi thẳng vào L_O (`main.py:339-340`), nên L_O có thể kéo σ của item positive đang ở top xuống để giảm khoản trừ. Trong khi đó L_I (`main.py:359`) chỉ ràng buộc thứ tự trên điểm thô, không giữ mức tuyệt đối.
- *Bằng chứng chống:*
  1. Baby và Allrecipes có cùng cơ chế nhưng σ không sụp.
  2. Bias đầu ra cuối của ItemRS (`out.2.bias`, tham số dịch đều mọi điểm, nhận gradient bằng 0 từ L_I) gần như không đổi: −0.07 đến +0.01 sau train, so với −0.03 lúc khởi tạo. Vậy mức tụt không đến từ tham số này.
- *Cách phân định:* chạy lại TikTok cùng seed, dùng `pos_sig.detach()` và `neg_sig.detach()` trong L_O.
  - σ vẫn về ~0: L_O không phải nguyên nhân.
  - σ giữ mức bình thường: đúng là do L_O.

Script đo: `sig_all_items.py`, `sig_init_vs_bias.py` (scratchpad session 2026-10-26).

### 4. "σ(y_i) đo popularity, không đo visibility": rút lại như một lỗi

Theo giả thuyết ở đầu file, `σ(y_i)` là điểm hấp dẫn dựa trên nội dung của item. Nó do ItemRS tính, chỉ nhìn feature đa phương thức và không nhìn user. Vì vậy trừ nó ở các item đang xếp quá cao là đúng ý đồ.

Chỉ cần tránh viết rằng σ tách riêng được hiệu ứng của việc thiếu hay đủ modality. Số đo không ủng hộ điều đó:

| Dataset | P(σ_full > σ_inc) | Spearman(σ, v_i) |
|---|---|---|
| Allrecipes | 0.34–0.39 | −0.23 đến −0.15 |
| Baby | 0.42–0.52 | −0.11 đến +0.03 |
| TikTok | 0.40–0.46 | −0.18 đến −0.09 |

Kết quả này chưa phải bằng chứng chống lại giả thuyết, vì hai lý do:
- Item thiếu modality đã được diffusion bù feature trước khi đưa vào ItemRS.
- "Đủ modality" chưa chắc đồng nghĩa với "được mô tả tốt".

### 5. Các điểm nhỏ: giữ (thiếu phân tích, không phải lỗi)

- **Softmax trên anchor không có temperature** (`mDiffusion_graph.py:89`). Similarity của top-10 anchor thường sát nhau, nên trọng số gần như đều. Câu "weighted by similarity" vì vậy hơi quá.
- **Completion được chạy lại mỗi epoch.** Việc này tốn chi phí, và chưa có ablation chứng minh nó cần thiết so với chạy một lần.
- **k-means trên e_u chạy lại mỗi epoch** (`n_init=10`). Nhãn group thay đổi giữa các epoch, và chưa có phân tích độ nhạy cho G=10, K_g=20.

Điểm đã kiểm tra và không có vấn đề: ma trận co-interaction trong retrieval (`models/graph_retrieval.py`) được dựng từ `train_mat`, nên không leak dữ liệu test.

---

## Điểm mới phát hiện khi đo

### 6. Thang đo của σ dao động mạnh giữa các seed

Trên Baby, median của `σ` thay đổi từ 0.02 đến 0.69 tùy seed, tức chênh khoảng 30 lần. Vì vậy "λ_cf = 1" không ứng với một mức hiệu chỉnh cố định: có seed hiệu chỉnh mạnh, có seed gần như không. Điều này làm tăng phương sai kết quả giữa các seed. Đã đo lại (điểm 3): Baby có median 0.47–0.69 ở 6 seed và ~0.02 ở seed 2, 9; Allrecipes có median 0.04–0.51. Nguyên nhân chưa rõ, có thể chung nguồn với điểm 3.

---

## Thứ tự ưu tiên

1. **Điểm 2 và 3:** chạy thí nghiệm phân định ở điểm 2 (train factual, chỉ trừ lúc inference), và nếu cần tách nguyên nhân thì chạy thêm thí nghiệm detach ở điểm 3. Kết quả quyết định có chuyển phép trừ sang lúc inference hay không.
2. **Điểm 3, phần hiện tượng:** ghi rõ trong ablation rằng trên TikTok module debias coi như tắt, bất kể nguyên nhân.
3. **Điểm 6:** xem lại sau khi có kết quả điểm 2 và 3.
4. **Điểm 1 (câu ở dòng 668) và điểm 5:** chỉ cần sửa câu chữ hoặc bổ sung phân tích.

## Ghi chú cho paper (không phải lỗi phương pháp)

Paper (dòng 509–520) giới thiệu TIE theo MACR, nhưng công thức trong code không phải TIE:
- Không có cặp factual/counterfactual, vì train và inference dùng cùng một điểm.
- Khoản bị trừ phụ thuộc vào điểm matching (qua `γ`), nên không phải điểm counterfactual `Y(M=c)`.
- Nếu factual có dạng cộng thì số hạng σ triệt tiêu trong TIE, nên không có mô hình factual nào cho ra eq:debiased.

Cách viết: gọi là "rank-aware calibration lấy cảm hứng từ TIE/CountER". Nếu thí nghiệm ở điểm 2 dẫn tới việc chuyển phép trừ sang lúc inference, cập nhật lại câu ở dòng 650.

---

## Ghi chú về dữ liệu đo

- Checkpoint dùng để đo: `checkpoint/<ds>/deconf-group-l1.0-k10-seed{0-9}/train_state.pth` (epoch cuối, ep299).
- Không đọc được: baby seed0 (KeyError) và seed1 (EOFError). Thiếu: tiktok seed2 và seed3.
- Script đo của session trước, `check_topk.py` (mô phỏng thay đổi tập top-K) và `sig_vs_missing.py` (σ so với tình trạng thiếu modality), đã mất cùng scratchpad. Script đo lại σ (2026-10-26): `sig_all_items.py`, `sig_init_vs_bias.py`.
