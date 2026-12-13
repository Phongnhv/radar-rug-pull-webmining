# Kết quả đợt 8–11 (pilot_v3, 13/12; đợt 8–10 trên Acer, đợt 11 trên Lenovo)

Nguồn: `experiments/eval_pilot_v3_{abl,c1,c23}.md` (commit 7a6a736). Test 24–27/8, n = 181.304, tỉ lệ dương 4,4%; ví tạo mới n = 36.765. Bootstrap ghép cặp theo khối 1 giờ, B = 300. Điểm của mỗi mô hình = trung bình 3 seed.

Mốc so sánh là bản đầy đủ **v3** (GBT + lan điểm k=1, `gbt_graph_k1_v3`), PR-AUC test **0,268 / 0,505 / 0,578 / 0,748** ở 0 / 30 / 60 / 300 s. So với GBT không đồ thị, v3 hơn +0,005 / +0,008 / +0,012 / +0,004 trên toàn bộ và +0,011 / +0,016 / +0,023 / +0,010 trên ví mới, KTC đều > 0.

Ký hiệu: Δ = PR-AUC(biến thể) − PR-AUC(v3). Dấu **\*** nghĩa là KTC 95% không chứa 0.

## 1. Ablation (đợt 8)

Các cột bị bỏ, đã đối chiếu với log của Acer, đều là cột lan điểm `g_*`, không có cột nền:
- Bỏ điểm tốt: 6 cột `g_*good*`.
- Bỏ điểm xấu: 8 cột `g_*bad*`.
- Bỏ phân vai: 10 cột `g_snp_*`/`g_late_*`.
- Bỏ bundle: 3 cột `n_slot_other`, `slot_other_sol`, `dev_buy_slot`.

| Biến thể | Toàn bộ 0 s | 30 s | 60 s | 300 s | Ví mới 0 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|---|---|---|---|
| Bỏ điểm tốt (chỉ BadRank) | −0,003\* | −0,005\* | −0,004\* | −0,005\* | −0,005 | −0,008\* | −0,008\* | −0,007\* |
| Bỏ điểm xấu (chỉ TrustRank) | +0,000 | −0,003\* | −0,002\* | −0,002\* | −0,000 | −0,003\* | −0,003\* | −0,002\* |
| Bỏ phân vai sniper (A1) | +0,001 | +0,001 | −0,001 | +0,001 | +0,000 | −0,000 | −0,002 | 0,000 |
| Bỏ đặc trưng bundle (A4) | +0,001 | +0,001 | −0,002\* | +0,000 | +0,001 | −0,001 | −0,003\* | −0,001 |
| Giữ ví hub (bỏ ngưỡng 2000) | −0,001 | +0,002\* | −0,001 | −0,002\* | −0,001 | +0,003\* | −0,000 | −0,002 |
| Bỏ cạnh ví tạo | +0,001 | −0,000 | −0,001 | −0,001 | +0,001 | +0,001 | −0,001 | −0,000 |
| k = 2 | −0,001 | −0,002\* | −0,001\* | −0,003\* | +0,000 | −0,001 | −0,003\* | −0,003\* |
| k = 3 | +0,001 | −0,002\* | −0,003\* | −0,001 | +0,001 | −0,001 | −0,003\* | −0,001 |

**Nhận xét:**
- **Hai phía điểm đều cần, phía "tốt" quan trọng hơn.** Bỏ điểm tốt mất 0,003–0,005 trên toàn bộ, tức khoảng một nửa phần lợi của lan điểm ở 30 s. Ở 300 s, bỏ điểm tốt còn kéo xuống ngang GBT không đồ thị (0,744 so với 0,745). Bỏ điểm xấu chỉ không ảnh hưởng ở 0 s, còn từ 30 s trở đi mất 0,002–0,003. Điều này hợp lý vì nhãn dương là "sống sót": dấu vết của ví từng mua token sống sót là tín hiệu trực tiếp.
- **Lợi ích không đến từ ví tạo.** Bỏ hẳn cạnh ví tạo khỏi đồ thị, kết quả không đổi (|Δ| ≤ 0,001, KTC chứa 0). Uy tín ví tạo đã có trong đặc trưng của GBT gốc; phần lan điểm thêm vào đến từ **ví người mua** (sniper, người mua sớm).
- **A1 và A4 không đóng góp gì cho lan điểm.** Điều này khớp với kết quả đợt 3 (v3 bằng v2 từ 30 s). Bỏ A4 chỉ hại nhẹ ở 60 s (−0,002), nên vẫn giữ trong bản cuối nhưng không nhận là cải tiến.
- **Ngưỡng hub cho kết quả lẫn lộn.** Giữ ví hub giúp ở 30 s (+0,002) nhưng hại ở 300 s (−0,002), nên giữ ngưỡng 2000 như thiết kế.
- **k = 1 là tốt nhất.** k = 2 và k = 3 kém hơn 0,001–0,003 ở hầu hết các mốc, khớp với A3 trên val. Lan xa hơn một bước mang thêm nhiễu nhiều hơn tín hiệu.

## 2. C1: độ giống tên token (đợt 9)

| So sánh | 0 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|
| v3 + tên so với v3 | −0,001 | −0,001 | −0,001\* | −0,003\* |
| GBT + tên so với GBT | −0,001 | −0,002\* | −0,000 | −0,003\* |
| Ví mới: v3 + tên so với v3 | −0,002 | +0,001 | −0,000 | −0,002\* |

**Không giúp, kể cả ở 0 s** (mốc mà C1 được kỳ vọng giúp). Ở 300 s còn hại rõ (−0,003). Đặc trưng ký tự n-gram trên tên và ký hiệu có lẽ quá nhiễu: tên trùng hoặc gần trùng rất phổ biến trên Pump.fun ở cả token sống lẫn token chết. Log cũng cho thấy 81% token có độ giống ≥ 0,5 với một token đã rug trong 24 giờ trước, và 98,5% có láng giềng tên. Như vậy đặc trưng gần như không phân biệt được token nào với token nào. Kết luận: bỏ C1 và ghi là kết quả âm. Phương án nhúng ngữ nghĩa bằng mô hình đã huấn luyện sẵn chưa thử, vì phải tải mô hình.

## 3. C2: GRU trên chuỗi lệnh sớm, và C3: stacking (đợt 10)

| Mô hình | 0 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|
| GRU chuỗi lệnh (PR-AUC) | 0,197 | 0,400 | 0,452 | 0,569 |
| v3 (PR-AUC) | 0,268 | 0,505 | 0,578 | 0,748 |
| Stacking v3 + GRU, Δ so với v3 | +0,000 | +0,000 | +0,001\* | +0,001\* |
| Stacking v3 + tên + GRU + XGB-Graph có nhãn, Δ so với v3 | +0,002 | +0,004\* | +0,001 | −0,001 |
| Stacking đủ, Δ so với XGB-Graph có nhãn | +0,005\* | +0,005\* | +0,007\* | +0,004\* |

**Nhận xét:**
- **GRU kém xa** v3, thua 0,07–0,18 PR-AUC, và thua cả GBT không đồ thị. GRU chỉ thấy 48 lệnh đầu với 6 đặc trưng mỗi lệnh cùng 3 đặc trưng tĩnh, trong khi GBT có các đặc trưng tổng hợp được thiết kế thủ công. Với lượng dữ liệu một tuần, học biểu diễn từ chuỗi thô không thay được đặc trưng thủ công. Chuỗi cũng rất ngắn: độ dài trung vị chỉ 1 / 8 / 9 / 10 lệnh ở 0 / 30 / 60 / 300 s, nên GRU có rất ít thứ để học.
- **Stacking gần như không thêm gì.** Ghép v3 với GRU chỉ được +0,001: điểm GRU gần như không mang thông tin mới. Hệ số của meta-learner xác nhận điều này: GBT 1,8–2,6, GRU chỉ 0,06–0,20. Bản ghép đủ bốn mô hình giúp rõ ở 30 s (+0,004, ví mới +0,006) nhưng ở 300 s lại kém nhẹ, vì meta-learner chỉ học trên 2 ngày val.
- So với baseline mạnh nhất (XGB-Graph có nhãn láng giềng), bản stacking đủ hơn ở mọi mốc. Tuy vậy, v3 một mình cũng đã hơn baseline này ở 60 s và 300 s.

## 3b. F4: dò tham số GNN có nhãn láng giềng (đợt 11, Lenovo RTX 4060)

Dò trên val ở mốc 60 s, seed 0, lưới hidden 64 × lr {0,003; 0,01} × dropout {0,2; 0,5}. Cả hai mô hình đều chọn lr = 0,01, dropout = 0,2. Val PR-AUC của các cấu hình chỉ chênh nhau 0,002–0,006 (SAGE 0,556–0,561; BWGNN 0,550–0,553), nên GNN cũng không nhạy với tham số. Hidden = 128 không dò, vì trên Acer nó tràn VRAM và ở cấu hình đã chạy xong cũng không hơn 64.

| Mô hình | 0 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|
| GraphSAGE + nhãn, đã dò (PR-AUC) | 0,261 | 0,500 | 0,562 | 0,718 |
| BWGNN + nhãn, đã dò (PR-AUC) | 0,261 | 0,495 | 0,560 | 0,714 |
| v3 hơn SAGE, toàn bộ | +0,007\* | +0,007\* | +0,016\* | +0,031\* |
| v3 hơn BWGNN, toàn bộ | +0,007\* | +0,012\* | +0,018\* | +0,034\* |
| v3 hơn SAGE, ví mới | +0,001 | +0,003 | +0,016\* | +0,027\* |
| v3 hơn BWGNN, ví mới | +0,004 | +0,011\* | +0,019\* | +0,035\* |

**Nhận xét:**
- **Dò tham số không thu hẹp khoảng cách.** Ở pilot_v2 chưa dò, lan điểm hơn GNN có nhãn 0,01–0,03 từ 30 s trở đi. Sau khi dò, khoảng cách vẫn như vậy.
- Ở 300 s, GNN thua cả GBT không đồ thị (0,743). Như vậy GNN thua không phải vì chưa tinh chỉnh tham số.
- **Tái lập:** v3 dựng lại trên Lenovo cho 0,269 / 0,507 / 0,578 / 0,748, còn trên Acer là 0,268 / 0,505 / 0,578 / 0,748, lệch ≤ 0,002.

## 4. Kết luận cho báo cáo

1. **Mô hình chính vẫn là v3**, hơn mọi baseline kể cả GNN đã dò tham số (GBT + lan điểm TrustRank/BadRank k=1, hub ≤ 2000, cửa sổ 7 ngày). Không cải tiến nào trong A2–A5, B1, B2, C1, C2 hơn v3 một cách nhất quán.
2. **Ablation xác nhận cơ chế:** lợi ích đến từ điểm lan qua ví người mua (không phải ví tạo), cần cả hai phía tốt và xấu, chỉ cần lan một bước.
3. Stacking là cách duy nhất cho lợi nhỏ ở 30 s. Nếu dùng làm "bản tốt nhất" thì phải ghi rõ lợi không đều giữa các mốc.
4. **Kết quả âm** cần ghi trung thực: C1 (tên), C2 (GRU), B1 (dòng tiền token), B2 (lịch sử ví), A3 (dò cấu hình đồ thị), A5 (nhóm lặp lại).

## 5. Chưa xong, hoặc cần kiểm tra thêm

- Các lợi ích ở đây đều nhỏ (≤ 0,01) và test chỉ có 4 ngày. Mở rộng tập test (câu hỏi mở 19/12) sẽ cho biết các khác biệt cỡ 0,002 có bền không.
