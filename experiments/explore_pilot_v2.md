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

*(E2: 2 giây)*

## E3. Sniper (mua trong 2 giây đầu) có lịch sử xấu
Lịch sử của ví = các token ví đó từng snipe trong 5 ngày trước, chỉ tính token tạo trước ít nhất 1 giờ (kết cục rút cạn trong giờ đầu đã biết).
**E3 LỖI:**
```
Traceback (most recent call last):
  File "C:\WorkPlace\radar-rug-pull-webmining\src\explore.py", line 367, in main
    fns[s](con, lo, hi)
  File "C:\WorkPlace\radar-rug-pull-webmining\src\explore.py", line 149, in e3
    con.execute(f"""CREATE TEMP TABLE sn AS
_duckdb.BinderException: Binder Error: Table "t" does not have a column named "is_new_creator"

Candidate bindings: : "creator"

LINE 2: ... WITH tka AS (SELECT t.mint, t.creator, t.created_ts, t.label, t.is_new_creator,
                                                                          ^^^^^^^^^^^^^^^^

```
*(E3: 0 giây)*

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

*(E7: 0 giây)*

