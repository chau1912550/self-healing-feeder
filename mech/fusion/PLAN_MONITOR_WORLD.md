# Kế hoạch: dựng lại thế giới 3D của trang Giám sát bằng Autodesk Fusion

Viết 28/11/2026 theo yêu cầu của chủ dự án: "vào Autodesk vẽ lại mô hình 3D các vật thể và cảnh để
đưa vào Monitor; phần 3D chưa đúng lắm so với các giá trị (chim, thành phố với đường phố, cây...),
nhiều thứ trong một thế giới". Chưa làm bước nào trong kế hoạch này.

## 1. Bây giờ đang sai ở đâu (đã thấy trên trang, commit `ad99ff7`)

`docs/monitor/feeder3d.js` vẽ mọi thứ bằng hình khối có sẵn của three.js:

| Thứ | Hiện tại | Vấn đề |
|---|---|---|
| Nhà | hộp chữ nhật + một dải cửa sổ, đặt lệch ngẫu nhiên quanh bus tải | không có loại nhà, có thể đè lên đường hoặc lên nhau, không quay mặt ra đường |
| Đường phố | chỉ vẽ phẳng trên texture mặt đất | không có mặt đường 3D, vỉa hè, giao lộ, đèn đường |
| Cây | hình nón + trụ | trông như đồ chơi; mọc cả lên đường và nhà (chỉ né theo bán kính) |
| Chim | hai tam giác | không ra hình chim |
| Cột điện | trụ + thanh ngang | không phân biệt cột 1 pha và 3 pha, không có sứ |
| Thiết bị (dao, điều áp, MBA, tụ) | hộp và trụ tô màu | dự án đã có mô hình SolidWorks thật (`docs/models/*.glb`) nhưng Giám sát chưa dùng |
| Trạm | hộp | đã có `substation.glb` |
| Tỉ lệ | lưới nào cũng ép vào 2.200 đơn vị | nhà cùng cỡ trên lưới 13 bus và lưới 8500 nút, không theo mét |

Trang Thực hành (`/lab/`) đã dùng chi tiết Fusion (`mech/fusion/lab_assets.py` → `docs/models/lab/*.stl`) cho
IEEE 123, nhưng chỉ cho một lưới và vẫn đặt nhà theo cách gần đúng.

## 2. Nguyên tắc (giữ luật trung thực)

1. **Mỗi vật thể là dữ liệu hoặc minh họa, và trang nói rõ cái nào là cái nào.**
   - Dữ liệu: tuyến dây và số pha, cột dọc tuyến, thiết bị ở đúng đoạn (`edge_kind` S/R/T), tụ ở đúng bus, **một
     nhà cho một điểm tải** (loại và cỡ theo kW của điểm tải), vùng và trạng thái vùng.
   - Minh họa: mặt đường, vỉa hè, lô đất, cây, chim, xe, đồi, đèn đường. Ghi trong chú giải và chân trang.
2. **Không thêm nhà giả.** Không lấp chỗ trống bằng nhà không có điểm tải; chỗ trống là cây, công viên, ruộng.
3. **Kích thước trong script Fusion là số tròn để minh họa**, ghi rõ trong docstring và `manifest.json`, không phải số
   nghiên cứu (như `lab_assets.py` đang làm).
4. Thiết bị điện dùng mô hình SolidWorks đã có (kích thước từ các bảng `*_MM` trong `shf/config.py`), không vẽ lại.

## 3. Danh sách vật thể

| Vật thể | Nguồn | Vai (role, để tô màu riêng) | Dữ liệu quyết định | Ngân sách tam giác (mục tiêu) |
|---|---|---|---|---|
| Cột 3 pha (xà, 3 sứ) | Fusion, đã có `pole` | wood, ins | đoạn 3 pha | ≤ 400 |
| Cột 1 pha (1 sứ đỉnh) | Fusion, mới | wood, ins | đoạn 1–2 pha | ≤ 250 |
| Cột có MBA treo | cột + `transformer.glb` | | `edge_kind` = T | |
| Dao, recloser, điều áp, tụ | `auto_switch.glb`, `recloser.glb`, `regulator.glb`, `capacitor.glb` | | `edge_kind` S/R, `caps` | |
| Trạm nguồn | `substation.glb` + hàng rào, cổng (Fusion, mới) | fence, gantry | `head_bus` | ≤ 1.500 |
| Nhà ở, cửa hàng, chung cư, văn phòng, nhà máy | Fusion, đã có 5 loại | wall, roof, trim, win | kW của điểm tải (5 nhóm) | ≤ 600 mỗi loại; bản LOD thấp ≤ 60 |
| Nhà nhỏ nông thôn (tải rất nhỏ, lưới hạ áp EU LV) | Fusion, mới | wall, roof, win | điểm tải kW rất nhỏ | ≤ 300 |
| Cây lá rộng, cây lá kim, bụi | Fusion, mới (thay `tree`) | trunk, leaf | minh họa | ≤ 200 / 150 / 60 |
| Chim (thân + 2 cánh rời để vỗ cánh) | Fusion, mới | body, wing | minh họa | ≤ 60 |
| Đèn đường | Fusion, mới | pole, lamp | minh họa, dọc đường | ≤ 120 |
| Xe con, xe tải nhỏ | Fusion, mới (tùy chủ dự án) | body, glass, wheel | minh họa | ≤ 300 |
| Mặt đường, vỉa hè, giao lộ | tạo trong trang từ tuyến dây (không qua Fusion) | | tuyến dây, số pha (độ rộng) | |

Xuất mỗi vai thành một file STL như `lab_assets.py` (đường đã chạy được), vào thư mục mới
`docs/models/world/` + `manifest.json` (kích thước thật bằng mét, trục lên, LOD). `/lab/` giữ nguyên
`docs/models/lab/` cho tới khi chủ dự án muốn đổi.

## 3b. Danh mục vật thể và dữ liệu điều khiển từng loại (28/11, theo yêu cầu "list ra… rồi vẽ 3D")

Chủ dự án đã chọn (28/11): **tỉ lệ A (minh họa)**, **có xe**, **giữ `/lab/` như cũ**.

**Đã kiểm trong 12 mô hình OpenDSS (28/11, script dò chỉ in ra, không ghi file):** trường `LineType` không được đặt ở lưới
nào (mọi đường dây đều là mặc định `oh`), không lưới nào có `CNData`/`TSData`. Nên "ngầm hay nổi" **không đọc thẳng được**
từ OpenDSS. Dấu hiệu có thật là **tên mã dây**: chứa `ug` → cáp ngầm (Ckt5 37 đoạn, Ckt24 777, J1 29, K1 48);
`triplex`/`secondary`/`2c_`/`4c_` → dây hạ thế vào nhà (8500 1.177, Ckt5 1.379, Ckt7 867, K1 318, EU LV 902);
Ckt24/Ckt5 có tên hình học kiểu cột (vd. `oh3p_fr8_n56…`). IEEE 37 dùng mã 721–724; tài liệu IEEE mô tả lưới 37 nút là
cáp ngầm nhưng mô hình không đánh dấu → chỉ vẽ ngầm nếu có trích dẫn trong README "References".

Cột "Loại": **Dữ liệu** = vị trí/số lượng lấy thẳng từ file; **Suy ra** = luật cố định trên dữ liệu (ghi luật);
**Minh họa** = không có trong dữ liệu.

| # | Nhóm | Vật thể | Loại | Lấy từ đâu / luật |
|---|---|---|---|---|
| 1 | Trên không | Cột 3 pha (xà 2,4 m, 3 sứ đứng, giá trung tính) | Dữ liệu | đoạn có `edge_phases` = 3 |
| 2 | Trên không | Cột 2 pha (xà ngắn, 2 sứ) | Dữ liệu | `edge_phases` = 2 |
| 3 | Trên không | Cột 1 pha (1 sứ đỉnh, giá trung tính) | Dữ liệu | `edge_phases` = 1 |
| 4 | Trên không | Cột néo cuối tuyến / góc (xà đôi, sứ néo, dây néo + cọc) | Suy ra | bus chỉ có 1 nhánh, hoặc tuyến đổi hướng > 30° |
| 5 | Trên không | Cột rẽ nhánh (2 xà vuông góc, 6 sứ) | Suy ra | bus có ≥ 3 nhánh |
| 6 | Trên không | Cột có MBA treo | Dữ liệu | `edge_kind` = T |
| 7 | Trên không | Dao, recloser, điều áp, tụ (mô hình SolidWorks) | Dữ liệu | `edge_kind` S / R, `caps` |
| 8 | Trên không | Dây hạ thế vào nhà | Suy ra | mã dây triplex/secondary |
| 9 | Ngầm | Tuyến cáp ngầm (rãnh, vạch báo cáp trên mặt đất) | Suy ra | mã dây có `ug` |
| 10 | Ngầm | Cột chuyển nổi–ngầm (ống bảo vệ cáp, 3 đầu cáp) | Suy ra | bus nối đoạn trên không với đoạn `ug` |
| 11 | Ngầm | Tủ MBA hợp bộ đặt nền (pad-mount) | Suy ra | `edge_kind` = T nằm trên đoạn `ug` |
| 12 | Ngầm | Tủ đóng cắt đặt nền | Suy ra | `edge_kind` = S trên đoạn `ug` |
| 13 | Ngầm | Nắp hố cáp | Minh họa | rải đều dọc tuyến `ug` |
| 14 | Nguồn | Trạm nguồn (`substation.glb`) + giàn thanh cái + hàng rào + cổng | Dữ liệu (vị trí) / Minh họa (hàng rào, giàn) | `head_bus` |
| 15 | Phụ tải | Một nhà cho một điểm tải: nhà nông thôn, nhà phố, cửa hàng, chung cư, văn phòng, nhà máy | Dữ liệu (số nhà, kW) / Suy ra (loại theo phân vị kW của chính lưới) | `loads` |
| 16 | Thành phố | Mặt đường, vỉa hè, giao lộ | Minh họa (đặt theo dữ liệu) | dọc tuyến dây; giao lộ ở bus ≥ 3 nhánh |
| 17 | Thành phố | Đèn đường | Minh họa | dọc đường |
| 18 | Thành phố | Xe con, xe tải nhỏ (chạy trên đường) | Minh họa | chủ dự án chọn "có xe"; bỏ ở lưới > 1.500 đoạn |
| 19 | Thiên nhiên | Cây lá rộng, cây lá kim, bụi | Minh họa | ô trống, không đè đường/nhà |
| 20 | Thiên nhiên | Chim (thân + 2 cánh rời) | Minh họa | vài đàn bay vòng |
| 21 | Thiên nhiên | Đồi, cỏ, ruộng | Minh họa | ngoài vùng có tuyến dây |

Fusion dựng (script `mech/fusion/world_assets.py` → `docs/models/world/`): mục 1–5, 9–15 (phần hàng rào/giàn), 15 (6 loại
nhà), 17–20. Mục 6–7 dùng GLB SolidWorks có sẵn; mục 16 và 21 dựng trong trang từ tuyến dây.

**Đã làm 28/11 ~12:45 (chưa commit):** chạy `world_assets.py` trong Fusion qua MCP → 25 chi tiết, 60 file STL + `manifest.json`
(347 KB), `mech/fusion/world_assets.f3d`; asset `fusion-world-assets` trong `workflow.toml`, đã `register_export`;
`check.py --tests` 285 passed, 0 failed. **Số tam giác (đo từ file STL) đều trong ngân sách**, vd. cột 3 pha 332/400, cột néo
464/500, giàn thanh cái 512/600, cây lá rộng 188/200, chim 52/60, xe con 152/300. Cách đạt: phần tròn dựng **nhiều mặt phẳng**
(lăng trụ/chóp cụt 8 cạnh, khối cầu 26 mặt), vì bộ chia lưới STL của Fusion chia trụ/cầu thật quá mịn (đo: 3 khối cầu →
15.764 tam giác ở mức Low; `normalDeviation` của STLExportOptions nhận **độ**, không phải radian). Đã chụp từng nhóm trong
Fusion (`viewport.saveAsImageFile`) để kiểm hình. Bước kế: trang xem trước thế giới dùng bộ vật thể này (mục 5 bước 1, 5).

**Bản xem trước (28/11 ~13:10, chưa commit): `docs/monitor/world-preview.html`** — 3 kiểu A Phố đêm / B Ngoại ô ban ngày /
C Sa bàn, trên IEEE 34 và EPRI Ckt5, dùng bộ vật thể Fusion + GLB SolidWorks, xếp theo mục 4. Đo trong khung trình duyệt
1600×900 (số thật):

| Lưới · kiểu | Điểm tải | Nhà đặt | Nhà đè | Nhà phải dời | Thiết bị T/S/R/tụ | Tam giác/khung | CPU vẽ (ms) |
|---|---|---|---|---|---|---|---|
| IEEE 34 · A | 28 | 28 | 0 | 5 | 1/1, 0/0, 2/2, 2/2 | 57.984 | 0,53 |
| IEEE 34 · B | 28 | 28 | 0 | 5 | như trên | 211.884 | 1,05 |
| IEEE 34 · C | 28 | 28 | 0 | 5 | như trên | 96.654 | 1,10 |
| Ckt5 · A | 1.372 | 1.372 | 0 | 912 | 584/584, 67/67, 0/0, 4/4 | 2.860.692 | 0,99 |
| Ckt5 · B | 1.372 | 1.372 | 0 | 847 | như trên | 3.168.988 | 0,73 |
| Ckt5 · C | 1.372 | 1.372 | 0 | 896 | như trên | 2.886.118 | 0,70 |

**Khung hình/giây chưa đo được đúng:** lần đầu IEEE 34 · A đo 240 khung/giây (khi cửa sổ đang được chọn); các lần sau mọi kiểu đều ~30,5–31,5
vì chính nhịp `requestAnimationFrame` của trang chỉ còn 30,5/giây (ứng dụng giới hạn khi cửa sổ không được chọn). Cần đo lại
với cửa sổ đang chọn. "CPU vẽ" chỉ là thời gian gửi lệnh vẽ trên CPU, không phải thời gian GPU. Phần lớn tam giác ở Ckt5 là
mô hình MBA SolidWorks lặp 584 lần (cần bản LOD thấp). Loại nhà theo dải kW tuyệt đối (<10 nhà nhỏ, 10–30 nhà phố, 30–80 cửa
hàng, 80–200 chung cư, 200–500 văn phòng, ≥500 nhà máy) thay cho phân vị, vì Ckt5 toàn tải nhỏ (0–17,3 kW) mà phân vị sẽ
biến tải 17 kW thành "nhà máy". Cáp ngầm chưa vẽ: `feeder_details.json` chưa có mã dây (cần thêm vào `export_feeder_details.py`).

**Đưa vào Giám sát thật (28/11 chiều, chưa commit): `docs/monitor/feeder3d.js` (`?v=20261128p`).** Chủ dự án muốn các chi tiết
nằm ngay trong khung "Lưới 3D" của `/monitor/`, không ở trang riêng. Đã làm:
- Nạp bộ Fusion (`docs/models/world/`) + GLB SolidWorks; cột theo số pha / rẽ nhánh / néo cuối; nhà theo dải kW, đặt trên lưới
  chiếm chỗ; cây, đèn đường, xe, chim, rào + giàn trạm.
- **Lỗi khung 3D trống** ("Cannot read properties of null (reading 'isInterleavedBufferAttribute')"): vật liệu `body` dùng
  chung cho chim (không màu riêng) và xe (màu riêng từng chiếc); three.js r128 dùng lại shader có `instanceColor` cho chim →
  hỏng. Sửa: vật liệu có màu riêng và không màu riêng tách nhau (`kitMat(role, tinted)`).
- **Cột thưa lại:** trước đây mỗi bus một cột → IEEE European LV (905 đoạn ngắn) thành hàng rào. Giờ luôn có cột ở chỗ rẽ
  nhánh, cuối tuyến, chỗ gấp khúc; bus đi thẳng chỉ có cột khi không có cột nào trong 45 đơn vị. Đo trong trình duyệt:
  EU LV 964 → 638 cột, IEEE 123 311 → 298, IEEE 34 98 → 98.
- Nhà cùng tỉ lệ với cột trên lưới nhỏ (`KS = SP`), chim nhỏ lại (`BS = SP × 3`, trước 18). Đo lại: EU LV 55/55 nhà đặt,
  2 phải dời, 0 đè; IEEE 123 85/85, 11 dời, 0 đè; IEEE 34 28/28, 7 dời, 0 đè; IEEE 13 9/9, 1 dời; IEEE 37 25/25, 3 dời.
- **Cửa sổ không tắt khi mất điện** (lỗi có từ trước bộ Fusion: vật liệu phát sáng trắng 0,9 không theo màu từng nhà). Giờ
  dùng vật liệu không chiếu sáng theo màu từng nhà: IEEE 123 sự cố Sw1 lúc T+0 tối hết, T+330 phút sáng lại.
- Chú thích 3D (EN/VI) ghi: mỗi điểm tải một nhà, loại nhà theo dải kW, loại cột theo số pha; khoảng cách cột, đường, khu
  vực, đồi, cây, đèn đường, xe, chim là minh họa.
- **Khung/giây vẫn chưa đo đúng:** khung trình duyệt bị ẩn/không được chọn khi đo (Ckt5 đêm: 35,4 khung/giây là số bị giới
  hạn). CPU cho mỗi khung (vòng `requestAnimationFrame`, Ckt5 đêm, 4 s): trung vị 0,5 ms, p95 0,8 ms; thời gian GPU chưa đo.
- Lưới lớn (dựng trong trình duyệt, kiểu Đêm, 0 lỗi console): 8500 1.177/1.177 nhà, 0 ép; J1 1.385/1.385, 0 ép;
  K1 320/320, 0 ép; M1 1.455/1.455, 0 ép. **Không đạt "0 nhà đè":** Ckt24 142/3.891 nhà phải ép chỗ (không tìm được ô
  trống, có thể đè đường hoặc nhà khác), Ckt7 106/833. Cách sửa có thể: thêm vòng tìm xa hơn hoặc nhà nhỏ hơn cho lưới dày.

**Bật hết + đo lag (28/11 chiều, `?v=20261128t`, chưa commit).** Chủ dự án: "đưa lên hết thử xem có lag hay k rồi sửa".
- Lưới lớn (> 1.500 đoạn) trước bị tắt bớt; giờ bật hết như lưới nhỏ: cột giữa nhịp, cột đủ xà/sứ, cây trong phố, đèn
  đường (bỏ giới hạn 400), xe, phát sáng (Đêm), bóng đổ (Ngày), mô hình SolidWorks cho mọi số lượng thiết bị. Bản cũ giữ sau
  `opt.lite` chỉ để đo so sánh.
- **Lỗi dữ liệu có từ trước, đã sửa:** thiết bị nối hai bus cùng tọa độ (đoạn dài 0) bị bỏ, nên 3D và chú thích đếm thiếu
  (Ckt5: dao 0/67, MBA 0/584; IEEE 123: điều áp 0/4, dao 8/9). Giờ cả 12 lưới khớp `feeder_details.json` (vd. 8500 dao 38,
  điều áp 4, MBA 1.178).
- Đo (API `bench(n, view)`: vẽ n khung liền, chờ GPU xong bằng `readPixels`; khung 714×433, góc toàn cảnh, máy chủ dự án
  GPU "NVIDIA GeForce RTX 4070 Laptop GPU"). Tiêu chí đặt trước: ≤ 16,7 ms/khung. **Đạt cả 12 lưới.** Nặng nhất IEEE 8500
  Ngày 1,87 ms (7,75 triệu tam giác), Đêm 1,61 ms (5,88 triệu); Ckt24 Ngày 1,14 ms (4,08 triệu); J1 Ngày 1,07 ms; Ckt5 Ngày
  0,90 ms (3,13 triệu); lưới nhỏ 0,39–0,74 ms. Dựng cảnh 22–69 ms.
- Khung/giây thật, khung trình duyệt đang chọn: IEEE 8500 Ngày bật hết **240 khung/giây**, khung chậm nhất 8,4 ms.
- Máy yếu chưa đo được ở đây → thêm tự kiểm lúc mở: đo 3 khung (có GPU); quá 12 ms/khung thì tắt phát sáng, bóng đổ, HiDPI,
  giữ mọi chi tiết (`api.quality`). Thử ép ngưỡng: chạy đúng, 0 lỗi, số tam giác không đổi.
- Không có lỗi "mất vật thể khi tâm bản đồ ra khỏi khung": InstancedMesh của r128 có `frustumCulled = false`.

**Hết nhà ép chỗ (28/11 chiều, `?v=20261128u`, chưa commit).** Nguyên nhân: nhiều tải trùng một tọa độ (phía hạ áp đặt ở
chỗ MBA): Ckt24 tối đa 71 tải/điểm (292 điểm có ≥ 5 tải), Ckt7 tối đa 168 tải/điểm; cách tìm dọc đường chỉ có ≤ 168 chỗ quanh
một điểm. Thêm bước tìm theo vòng vuông quanh điểm (thẳng hàng với đường dây, tối đa 40 vòng) khi hết chỗ dọc đường →
thành cụm nhà. Đo lại 12 lưới (Ngày): **0 nhà ép ở cả 12**; số nhà đặt = số điểm tải; nhờ vòng: Ckt7 115, Ckt24 187, các lưới
khác 0. Thời gian khung lần đo này 1,2–4,3 ms (trang ở trạng thái ẩn khi đo, máy chậm hơn lần trước cả ở 8500 vốn không dùng
bước mới; số tam giác không đổi), vẫn dưới 16,7 ms.

**Cáp ngầm (28/11 chiều, `?v=20261128y`, chưa commit).**
- Dữ liệu: `scripts/export_feeder_details.py` thêm `ug_edges` (đoạn có mã dây bắt đầu `ug_`/`ug-`; dò cả 12 mô hình: mọi mã
  cáp đều có dạng này, không mô hình nào đặt `LineType`) và `ug_rule`; chạy lại → `results/feeders/feeder_details.json` + run
  record; `scripts/build_study_site.py` chép sang `docs/study/` (`data.js` không đổi). Đoạn ngầm vẽ được: Ckt5 37, Ckt24 777,
  J1 28 (mô hình có 29 đường cáp), K1 48; 8 lưới kia 0.
- Luật vẽ: bus nối nhau qua dao dài 0 coi là một điểm. Điểm có cả dây trên không và cáp → một **cột chuyển nổi–ngầm**, thiết bị ở
  đó vẫn trên cột (Ckt5: dây trên không → dao → cáp, 33 chỗ). Điểm chỉ có cáp → không cột; MBA/dao ở đó → **tủ đặt nền**. Cáp
  vẽ sát đất, mảnh (×0,45), vẫn đổi màu theo trạng thái vùng; **vạch báo cáp** cam đứt quãng trên bản đồ mặt đất; **nắp hố cáp**
  (minh họa) mỗi ~80 đơn vị.
- Đo: Ckt5 37 đoạn / 67 cột chuyển / 0 tủ MBA; Ckt24 777 / 108 / 619; J1 28 / 25 / 24; K1 48 / 15 / 32; số dao và MBA vẫn
  khớp dữ liệu; 0 nhà ép; 0 lỗi console; 1,2–1,8 ms/khung. Chú thích 3D có mục "đoạn cáp ngầm N (mã dây ug_…)"; danh sách
  minh họa thêm "nắp hố cáp". Lưu ý: luật lần đầu (dao cạnh cáp → tủ đặt nền) sai ở Ckt5, đã sửa trước khi chốt.
- Kiểm: provenance 28/68 PASS; `check.py --tests` 285 passed 0 failed (sau `python -m shf.dashboard` vì SHA mới); copy-lint 0/0.

## 4. Xếp thế giới từ dữ liệu (làm trong `feeder3d.js`)

1. **Tỉ lệ.** Tọa độ trong `feeder_maps.json` đã quy về 0–1000 nên không biết mét thật. Hai cách, chủ dự án chọn:
   - A (mặc định): một tỉ lệ minh họa cho mỗi lưới, chọn sao cho độ dài đoạn trung vị bằng một khoảng cột giả
     định; ghi "tỉ lệ minh họa" trên trang.
   - B: sửa `scripts/export_feeder_maps.py` để ghi thêm `span` gốc và đơn vị tọa độ của OpenDSS, chạy lại (có run
     record mới). Đơn vị buscoords khác nhau giữa các lưới và có lưới không rõ đơn vị, nên phải kiểm từng lưới
     trước khi dùng.
2. **Đường phố:** dải mặt đường dọc mỗi đoạn dây (rộng theo số pha), đĩa giao lộ ở bus có ≥ 3 nhánh, vỉa hè hai bên.
   Gộp thành một mesh mỗi loại (một lần vẽ).
3. **Lô nhà:** mỗi điểm tải lấy đoạn đường gần nhất, đặt nhà ở bên đường, quay mặt ra đường, lùi vào vỉa hè;
   dùng lưới chiếm chỗ 2D để không đè đường, không đè nhau (nếu kẹt thì đẩy ra xa hơn và ghi số nhà bị đẩy).
   Loại nhà theo nhóm kW của lưới đó (chia nhóm theo phân vị của chính lưới, tính trên trang từ `feeder_details.json`).
4. **Cột:** theo khoảng cột dọc mỗi đoạn; loại cột theo số pha; thiết bị GLB gắn vào cột ở đúng đoạn.
5. **Cây:** lấy mẫu Poisson-disk trong ô trống (không phải đường, lô nhà, trạm); thưa ở lõi, dày ở rìa đồi.
6. **Chim:** vài đàn bay vòng, vỗ cánh (quay 2 cánh); thỉnh thoảng đậu trên dây. Tắt khi người xem chọn giảm chuyển động.
7. **Đèn đường và cửa sổ:** bật ban đêm; cửa sổ theo trạng thái vùng (có điện / mất điện) như hiện tại.
8. **Lưới lớn** (> 1.500 đoạn: 8500, Ckt5, Ckt7, Ckt24, J1, K1, M1): dùng bản LOD thấp, InstancedMesh cho mọi thứ lặp lại,
   bỏ xe, giảm cây.

## 5. Các bước

| # | Việc | Ra gì | Kiểm |
|---|---|---|---|
| 1 | Cho chủ dự án xem trước 2–3 kiểu (vd. phố đông / ngoại ô / mô hình sa bàn) trên IEEE 34 và Ckt5 bằng hình khối tạm, chọn kiểu (luật xem trước của chủ dự án) | `docs/monitor/world-preview.html` | chủ dự án chọn |
| 2 | Viết `mech/fusion/world_assets.py` (cột 1 pha, nhà nông thôn, 3 loại cây, chim, đèn đường, hàng rào trạm, xe nếu duyệt), tái dùng hàm `box/cyl/sphere/gable` của `lab_assets.py` | script | đọc lại code |
| 3 | Chạy trong Fusion qua Fusion MCP Server `http://127.0.0.1:27182/mcp` (`fusion_mcp_execute`, xem memory `fusion-mcp-server`); Fusion phải đang mở | `docs/models/world/*.stl`, `manifest.json`, `mech/fusion/world_assets.f3d` | chụp màn hình Fusion (computer-use) xem hình; đếm tam giác mỗi file so với ngân sách |
| 4 | Thêm asset `fusion-world-assets` vào `workflow.toml`, chạy `scripts/register_export.py fusion-world-assets` | `exports/registered.json` | `harness/check.py` |
| 5 | `feeder3d.js`: nạp manifest + STL + GLB, xếp thế giới theo mục 4, LOD | engine | mở 12 lưới, không lỗi console |
| 6 | Đưa vào `/monitor/`, sửa chú giải (cái nào dữ liệu, cái nào minh họa), EN/VI | trang | copy-lint 0 FAIL; `check.py --tests` 0 failed |
| 7 | Commit khi chủ dự án bảo; push khi chủ dự án chốt `/ship` | commit | |

## 6. Tiêu chí xong (đặt trước khi làm, báo số thật khi đo)

- Số nhà = số điểm tải của lưới (đếm trong code, in ra console khi chạy thử), trên cả 12 lưới.
- 0 nhà đè lên mặt đường, 0 nhà đè nhau (kiểm bằng lưới chiếm chỗ; nếu không đạt thì báo số nhà vi phạm).
- Mỗi đoạn S/R/T và mỗi tụ trong `feeder_details.json` có đúng một mô hình thiết bị ở đúng chỗ.
- Tốc độ khung hình đo trong cửa sổ trình duyệt thật ở 1600×900: mục tiêu ≥ 30 khung/giây trên IEEE 123 và
  ≥ 20 trên Ckt24. Đo rồi ghi số thật, kể cả khi không đạt.
- Ba kiểu cảnh Đêm / Ngày / Bản vẽ đều đúng; tắt chuyển động thì chim, xe, nhịp sáng đều dừng.
- Chú giải và chân trang ghi rõ: tuyến dây, thiết bị, điểm tải là dữ liệu; đường, nhà, cây, chim, xe là minh họa.

## 7. Câu hỏi cho chủ dự án (trước bước 1)

1. Tỉ lệ: cách A (minh họa) hay B (đọc mét thật từ OpenDSS, phải chạy lại export)?
2. Có thêm xe chạy trên đường không?
3. `/lab/` có chuyển sang bộ vật thể mới luôn không, hay giữ như cũ?

## 8. Rủi ro đã biết

- Fusion phải đang mở và bật Fusion MCP Server; script không được gọi `ui.messageBox` (treo Fusion).
- Ảnh chụp WebGL từ trình duyệt headless ra màu đen: kiểm trong cửa sổ trình duyệt thật (browser pane).
- Lưới lớn có hàng nghìn điểm tải: nếu tốc độ khung hình không đạt thì báo số đo thật, rồi giảm LOD hoặc gộp mesh,
  không âm thầm bỏ bớt nhà.
- Trình duyệt giữ JS cũ: đổi `?v=` của `feeder3d.js` mỗi lần sửa.
