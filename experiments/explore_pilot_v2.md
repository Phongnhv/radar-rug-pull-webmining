# Khám phá dữ liệu (pilot_v2)

Token tạo 2026-08-15 → 2026-08-28 (không tính token bị loại).

## E1. Bảng other/transfer trên HF (chuyển SOL)
52 file transfer, ngày 20260815 → 20260908 (25 ngày có file).
Ngày của pilot (data_start → hết test) không có file transfer: 20260810, 20260811, 20260812, 20260813, 20260814.

File mẫu `transfer_20260824T065306.parquet`: 346,554 dòng. Schema:
| column_name | column_type |
|---|---|
| block_time | TIMESTAMP WITH TIME ZONE |
| slot | BIGINT |
| tx_index | INTEGER |
| signature | VARCHAR |
| payload_hash | BLOB |
| from_wallet | VARCHAR |
| to_wallet | VARCHAR |
| amount | BIGINT |
| token_address | VARCHAR |
| instruction_index | INTEGER |
| is_pump_style_mint | BOOLEAN |
| event_ts | TIMESTAMP WITH TIME ZONE |
| ingested_at | TIMESTAMP WITH TIME ZONE |
| source_topic | VARCHAR |

Cột đoán: nhận = `to_wallet`, gửi = `from_wallet`, thời gian = `block_time`, lượng = `amount`.
Khoảng thời gian trong file: 2026-08-23 18:53:00.752676+00:00 → 2026-08-24 06:53:05.884604+00:00; 346,554 lệnh chuyển, 32,030 ví nhận.
Phân vị lượng chuyển 10/50/90/99%: [10518.0, 428423146.5, 1037522541323.0, 212291346481130.2]
Ví tạo của các token tạo trong khoảng của file có xuất hiện trong bảng transfer không:
| n_token | creator_nhan_sol | creator_gui_sol |
|---|---|---|
| 16,435 | 0.09589 | 0.09638 |

Kết luận: HF có bảng chuyển SOL (from_wallet, to_wallet, amount), nên B1 khả thi. Nhưng bảng chỉ có từ 15/08 (thiếu 10–14/08 của cửa sổ lịch sử pilot), và trong một file 12 giờ chỉ ~9,6% ví tạo có nhận hoặc gửi SOL. Cần đọc nhiều file trước lúc tạo token mới biết độ phủ thật trước khi quyết định B1.

*(E1: 5 giây)*

## E2. Bundle: ví khác ví tạo mua ngay trong slot tạo token
Theo `n_bundle` (số ví khác ví tạo mua trong slot tạo):
| nhom | n | ti_le | song_sot | rut_can_1h | song_sot_vi_moi |
|---|---|---|---|---|---|
| <1 | 317,952 | 0.6256 | 0.0232 | 0.6393 | 0.0453 |
| <2 | 36,337 | 0.0715 | 0.0515 | 0.8146 | 0.0727 |
| <4 | 74,091 | 0.1458 | 0.0583 | 0.8274 | 0.081 |
| <8 | 64,379 | 0.1267 | 0.0902 | 0.7561 | 0.1267 |
| >=8 | 15,451 | 0.0304 | 0.1958 | 0.5724 | 0.1866 |

Theo `n_sec0` (số ví khác ví tạo mua trong giây 0):
| nhom | n | ti_le | song_sot | rut_can_1h | song_sot_vi_moi |
|---|---|---|---|---|---|
| <1 | 297,325 | 0.585 | 0.0209 | 0.6263 | 0.0402 |
| <2 | 45,079 | 0.0887 | 0.0433 | 0.8423 | 0.0645 |
| <4 | 68,769 | 0.1353 | 0.0532 | 0.8341 | 0.0743 |
| <8 | 70,832 | 0.1394 | 0.0823 | 0.7721 | 0.1151 |
| >=8 | 26,205 | 0.0516 | 0.181 | 0.5893 | 0.1814 |

Theo việc ví tạo có tự mua trong slot tạo (dev buy):
| dev_buy | n | song_sot | rut_can_1h |
|---|---|---|---|
| 0 | 74,616 | 0.0081 | 0.1495 |
| 1 | 433,594 | 0.0502 | 0.7853 |

Kết luận: bundle phổ biến (37% token có ≥1 ví khác mua trong slot tạo), nhưng gắn với tỉ lệ sống sót CAO hơn (2,3% khi không có → 19,6% khi ≥8 ví), không thấp hơn. Giả thuyết A4 "bundle là dấu hiệu tự bơm → rug" bị BÁC BỎ theo chiều đó, nhưng bundle vẫn là đặc trưng mạnh nên vẫn nên thêm A4. Token không có dev buy gần như chắc chết (sống 0,8%).

*(E2: 2 giây)*

## E3. Sniper (mua trong 2 giây đầu) có lịch sử xấu
Lịch sử của ví = các token ví đó từng snipe trong 5 ngày trước, chỉ tính token tạo trước ít nhất 1 giờ (kết cục rút cạn trong giờ đầu đã biết).
| nhom | n | song_sot | song_sot_vi_moi |
|---|---|---|---|
| 0 sniper | 222,127 | 0.011 | 0.023 |
| sniper chưa có lịch sử | 9,568 | 0.0292 | 0.0481 |
| max tỉ lệ xấu < 0,5 | 3,205 | 0.1017 | 0.1378 |
| 0,5–0,9 | 163,779 | 0.0891 | 0.1031 |
| >= 0,9 | 109,531 | 0.0433 | 0.0982 |

| corr_mean_bad_label | tb_sniper | co_sniper_ls |
|---|---|---|
| -0.2304 | 3.18 | 0.5441 |

Kết luận: 54% token có sniper với lịch sử ≥3 token. Trong số đó, tỉ lệ sống sót giảm khi lịch sử sniper xấu hơn (0,10 → 0,089 → 0,043; tương quan mean_bad–nhãn −0,23). Như vậy ỦNG HỘ A1: tách vai sniper và dùng lịch sử xấu của sniper. Riêng token không có sniper sống rất thấp (1,1%), nên "có sniper" tự nó là tín hiệu tích cực.

*(E3: 3 giây)*

## E4. Nhóm người mua sớm lặp lại giữa các token
5 người mua đầu tiên (khác ví tạo, trong 60 giây), bỏ ví xuất hiện ở > 200 token. Token đích: tập test; token trước: tạo trong 24 giờ trước đó. Bảng mô tả, có dùng nhãn token trước.
| max_chung | n | ti_le | song_sot |
|---|---|---|---|
| 0 | 107,593 | 0.5934 | 0.0229 |
| 1 | 43,903 | 0.2422 | 0.0636 |
| 2 | 11,970 | 0.066 | 0.0869 |
| 3 | 11,298 | 0.0623 | 0.0795 |
| >=4 | 6,540 | 0.0361 | 0.1245 |

Cặp token chung ≥ 2 người mua sớm: kết cục token sau theo kết cục token trước
| nhan_token_truoc | n_cap | song_sot_token_sau |
|---|---|---|
| 0 | 431,926 | 0.0641 |
| 1 | 38,112 | 0.1592 |

Kết luận: người mua sớm lặp lại nhiều (≥4 ví chung với một token trong 24 giờ trước) đi kèm tỉ lệ sống sót 12,5%, so với 2,3% khi không có ví chung. Với các cặp chung ≥2 người mua sớm, nếu token trước sống thì token sau sống 15,9%, so với 6,4% nếu token trước chết. ỦNG HỘ A5 (nhóm người mua quay lại cùng nhau, và kết cục lan theo nhóm).

*(E4: 3 giây)*

## E5. Token trùng tên/ký hiệu (đặc trưng name_dup_24h, sym_dup_24h, nm_prev_* trong đặc trưng nền)
| sym_dup_24h | n | song_sot |
|---|---|---|
| 0 | 120,031 | 0.0665 |
| 1–2 | 75,995 | 0.0601 |
| 3–9 | 103,695 | 0.0455 |
| >=10 | 208,489 | 0.0245 |

| name_dup_24h | n | song_sot |
|---|---|---|
| 0 | 171,900 | 0.0661 |
| 1–2 | 99,208 | 0.0454 |
| 3–9 | 126,212 | 0.0315 |
| >=10 | 110,890 | 0.0229 |

| ten_truoc_da_len_san | ten_truoc_bi_rut | n | song_sot |
|---|---|---|---|
| 0 | 0 | 234,238 | 0.0481 |
| 0 | 1 | 204,123 | 0.0393 |
| 1 | 0 | 1,481 | 0.0885 |
| 1 | 1 | 68,368 | 0.0433 |

Kết luận: ký hiệu hoặc tên trùng nhiều trong 24 giờ thì tỉ lệ sống sót giảm rõ (ký hiệu: 6,7% → 2,5%; tên: 6,6% → 2,3%). Token trùng tên với một token trước đã lên sàn mà không bị rút sống 8,9%. ỦNG HỘ C1 (nhúng tên), và đặc trưng trùng tên hiện có đã mang tín hiệu.

*(E5: 0 giây)*

## E6. Trôi theo ngày
| ngay | n | song_sot | len_san | rut_can_1h | vi_moi | khong_lenh | trung_vi_lenh |
|---|---|---|---|---|---|---|---|
| 15/08 | 33,143 | 0.0425 | 0.0188 | 0.689 | 0.1678 | 0.1324 | 14 |
| 16/08 | 31,507 | 0.043 | 0.0183 | 0.7002 | 0.1794 | 0.1288 | 13 |
| 17/08 | 37,844 | 0.0486 | 0.0178 | 0.6539 | 0.2297 | 0.1566 | 10 |
| 18/08 | 39,159 | 0.0414 | 0.0185 | 0.6767 | 0.2173 | 0.1432 | 10 |
| 19/08 | 46,031 | 0.0366 | 0.0162 | 0.7187 | 0.1831 | 0.1088 | 12 |
| 20/08 | 40,179 | 0.0387 | 0.0156 | 0.6766 | 0.1995 | 0.1385 | 10 |
| 21/08 | 37,965 | 0.0457 | 0.021 | 0.6991 | 0.1999 | 0.1068 | 12 |
| 22/08 | 32,432 | 0.0512 | 0.0222 | 0.6852 | 0.219 | 0.1059 | 12 |
| 23/08 | 28,646 | 0.0529 | 0.0207 | 0.6915 | 0.2165 | 0.0862 | 12 |
| 24/08 | 37,880 | 0.0526 | 0.0186 | 0.6825 | 0.2378 | 0.1047 | 10 |
| 25/08 | 44,274 | 0.0421 | 0.0181 | 0.6818 | 0.2043 | 0.1285 | 10 |
| 26/08 | 46,454 | 0.0443 | 0.0212 | 0.7024 | 0.1866 | 0.0956 | 13 |
| 27/08 | 52,696 | 0.0397 | 0.0181 | 0.7216 | 0.1907 | 0.0923 | 13 |

PR-AUC theo ngày test của từng mô hình: xem experiments/eval_<tag>*.md.
Kết luận: tỉ lệ sống sót dao động 3,7–5,3% theo ngày, không có xu hướng rõ. Tỉ lệ ví tạo mới 17–24%, token 0 lệnh 9–16%. Trôi theo ngày ở mức nhẹ, nên A2 (suy giảm theo thời gian) chỉ được ủng hộ yếu. Chưa có độ quan trọng đặc trưng theo cửa sổ (E6 chưa làm phần này).

*(E6: 0 giây)*

## E8. Thống kê đồ thị
Ví–token (lệnh trong 300 giây đầu, cả kỳ): 608,573 ví; bậc phân vị 50/90/99/99,9%: [3.0, 19.0, 211.0, 1227.8559999999125]; max 87,325.
| nguong_hub | so_vi_hub | ti_le_canh |
|---|---|---|
| 200 | 6,452 | 0.4714 |
| 500 | 2,006 | 0.3352 |
| 1,000 | 780 | 0.2496 |
| 2,000 | 333 | 0.1865 |
| 5,000 | 117 | 0.1212 |

Lưu ý: lan điểm bỏ hub theo bậc trong cửa sổ 7 ngày trước mỗi giờ, nên con số trên (cả kỳ) là cận trên.
Đồ thị hai phía ví–token một ngày test (2026-08-24, lệnh ≤ 60 giây, bỏ hub > 2000): 37,880 token, 94,241 ví, 444,698 cạnh; thành phần lớn nhất chứa 85.5% token; 7.7% token đứng riêng.

Đồ thị token–token của baseline SOTA (mọi token):
| moc | so_canh | nut_co_lang_gieng | bac_vao_tb | bac_vao_p99 |
|---|---|---|---|---|
| 0 s | 4,244,492 | 0.862 | 5.97 | 30 |
| 30 s | 15,756,438 | 0.9106 | 22.16 | 241 |
| 60 s | 18,670,388 | 0.9147 | 26.26 | 320 |
| 300 s | 23,198,993 | 0.9207 | 32.63 | 465 |

Kết luận: bậc ví đuôi rất dài (trung vị 3, p99 211, max 87.325). 6.452 ví có bậc >200 chiếm 47% cạnh, còn ngưỡng 2.000 chỉ bỏ 333 ví (19% cạnh). Ngưỡng hub ảnh hưởng mạnh tới đồ thị, nên ỦNG HỘ chọn ngưỡng hub trên val trong A3. Đồ thị một ngày liên thông tốt: 85,5% token nằm trong thành phần lớn nhất.

*(E8: 7 giây)*

## E9. Thời gian từ lúc tạo đến khi bị rút cạn / lên sàn
| n | co_rut_can | rut_trong_giay_0 | le_5s | le_30s | le_60s | le_300s | le_1h |
|---|---|---|---|---|---|---|---|
| 508,210 | 0.7505 | 0.017 | 0.1183 | 0.3192 | 0.4109 | 0.5805 | 0.692 |

Tỉ lệ trên tính trên mọi token (token chưa bị rút cạn tính là 0). Phân vị thời gian (giây) với token bị rút cạn và token lên sàn:
| loai | n | p10_25_50_75_90 |
|---|---|---|
| lên sàn | 9,526 | [44.0, 140.0, 432.0, 3157.0, 121432.5] |
| rút cạn | 381,414 | [3.0, 11.0, 46.0, 233.0, 1825.0] |

Token còn ‘sống’ (chưa rút cạn) tại mỗi mốc chấm, và tỉ lệ sống sót trong số đó:
| moc_s | con_song | song_sot |
|---|---|---|
| 0 | 499,554 | 0.0447 |
| 30 | 345,985 | 0.0617 |
| 60 | 299,409 | 0.0702 |
| 300 | 213,185 | 0.0932 |

Kết luận: trung vị thời gian bị rút cạn là 46 giây; 32% token bị rút trong 30 giây, 41% trong 60 giây, 58% trong 300 giây. Tới mốc 60 giây chỉ còn 299k/500k token sống, và tỉ lệ sống sót trong nhóm còn lại tăng từ 4,5% lên 7,0%. Điều này giải thích vì sao 30–60 giây là mốc quan trọng: phần lớn rug đã xảy ra, nhưng vẫn còn sớm để cảnh báo.

*(E9: 0 giây)*

## E7. Phân tích lỗi: GBT + lan điểm k=1, mốc 60 giây, tập test
Ngưỡng MCC (trung bình các seed, chọn trên val): 0.3176.
| nhom | gia_tri | n | ti_le_duong | recall | precision | fp | fn |
|---|---|---|---|---|---|---|---|
| ví tạo mới | 0 | 144,539 | 0.0366 | 0.4818 | 0.64 | 1433 | 2740 |
| ví tạo mới | 1 | 36,765 | 0.074 | 0.4254 | 0.5881 | 811 | 1564 |

| nhom | gia_tri | n | ti_le_duong | recall | precision | fp | fn |
|---|---|---|---|---|---|---|---|
| có lệnh trong 60 giây | 0 | 19,342 | 0.0007 | 0 |  | 0 | 13 |
| có lệnh trong 60 giây | 1 | 161,962 | 0.0494 | 0.4634 | 0.6229 | 2244 | 4291 |

| nhom | gia_tri | n | ti_le_duong | recall | precision | fp | fn |
|---|---|---|---|---|---|---|---|
| có bundle | 0 | 117,536 | 0.0244 | 0.1688 | 0.5769 | 355 | 2384 |
| có bundle | 1 | 63,768 | 0.0806 | 0.6266 | 0.6304 | 1889 | 1920 |

| nhom | gia_tri | n | ti_le_duong | recall | precision | fp | fn |
|---|---|---|---|---|---|---|---|
| lên sàn (nhãn dương) | 0 | 177,857 | 0.0275 | 0.467 | 0.5062 | 2232 | 2611 |
| lên sàn (nhãn dương) | 1 | 3,447 | 0.9025 | 0.4558 | 0.9916 | 12 | 1693 |

Nhãn dương bị bỏ sót (FN): còn hoạt động hay lên sàn
| len_san | n | diem_tb |
|---|---|---|
| 0 | 2,611 | 0.1188 |
| 1 | 1,693 | 0.1298 |

Kết luận: mô hình bỏ sót gần hết token không có bundle (recall 16,9%, so với 62,7% khi có bundle). Gần một nửa nhãn dương lên sàn bị bỏ sót (recall 45,6%). Token không có lệnh trong 60 giây gần như luôn chết (dương 0,07%) và mô hình đúng khi chấm thấp. Hướng cải thiện là tín hiệu cho token sống sót mà không có bundle, ví dụ hoạt động muộn và nhóm người mua (A5).

*(E7: 0 giây)*

