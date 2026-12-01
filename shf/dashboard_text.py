"""English and Vietnamese text for the report page: questions & answers and the glossary.

Answers are templates. `{name}` fields are filled from the latest results by
shf/dashboard.py (see `numbers()`), so the page never quotes a stale number.
Entries with needs_ea=True use the error analysis and are skipped until
scripts/error_analysis.py has been run; entries with needs_h=True use the hourly
restoration study (scripts/hourly_restoration.py) and are skipped until it has run.
"""

CATEGORIES = [  # (key, English, Vietnamese)
    ("project", "Project", "Dự án"),
    ("results", "Results", "Kết quả"),
    ("model", "Model", "Mô hình"),
    ("restoration", "Restoration", "Khôi phục"),
    ("limits", "Limits & next steps", "Giới hạn & bước tiếp"),
]

FAQ = [
    {"id": "problem", "cat": "project",
     "q": ("What problem does this project solve?",
           "Dự án này giải quyết vấn đề gì?"),
     "a": ("<p>When a fault trips the feeder-head recloser to lockout, the whole feeder goes dark and a crew has to "
           "patrol the line to find the fault. This study (1) tells the operator <b>which of the 10 switching zones</b> "
           "holds the fault, using only measurements that reclosers and automated switches already record, and "
           "(2) <b>isolates that zone and restores the healthy ones</b> through tie switches, closing a tie only when a "
           "power flow shows every limit is met. Utilities call this FLISR.</p>",
           "<p>Khi sự cố làm recloser đầu tuyến cắt hẳn (lockout), cả tuyến mất điện và đội sửa chữa phải đi dọc "
           "đường dây để tìm chỗ hỏng. Nghiên cứu này (1) chỉ ra <b>sự cố nằm ở vùng nào trong 10 vùng</b>, chỉ dùng "
           "số đo mà recloser và dao tự động vốn đã ghi lại, và (2) <b>cô lập vùng đó rồi cấp điện lại cho các vùng "
           "còn lành</b> qua dao liên lạc (tie), chỉ đóng tie khi tính trào lưu công suất cho thấy mọi giới hạn đều "
           "đạt. Các công ty điện gọi hệ thống này là FLISR.</p>")},
    {"id": "real-data", "cat": "project",
     "q": ("Is this real utility data?",
           "Đây có phải dữ liệu thật của công ty điện không?"),
     "a": ("<p>No. The feeder faults and switching plans on this page are <b>simulated in OpenDSS</b> (60 Hz phasors) on the IEEE 123-bus "
           "test feeder: {faults} faults across all four types (0.01–400 Ω nominal). Ground faults at 100 Ω or more "
           "use an <b>intermittent arcing HIF</b> equivalent 60 Hz resistance (Emanuel two-diode describing function + "
           "45% intermittent conduction probability + contact-path jitter, capped at 2,500 Ω); each event also draws "
           "<b>independent per-zone loading</b> (±30% 1σ), <b>pre-to-post load drift</b> (0.8% zone / 1.5% spot), and "
           "<b>CT/PT measurement errors</b> (systematic ratio/angle bias, 1% / 0.5° random noise, and a 0.5 A / "
           "0.001 pu additive floor).</p><p>Even with those upgrades, this is still a 60 Hz phasor simulation without "
           "EMTP transients, CT core saturation, or cycle-by-cycle arc harmonics (harmonics are examined in LTspice "
           "§2b and the Tier-1 / §2d Edge HIF Sensor). Real deployment would require validation on utility field event "
           "records.</p>",
           "<p>Không. Các sự cố lưới và phương án khôi phục trên trang này được <b>mô phỏng trong OpenDSS</b> (miền phasor 60 Hz) trên lưới thử nghiệm "
           "IEEE 123-bus: {faults} sự cố đủ 4 loại (điện trở danh định 0.01–400 Ω). Sự cố chạm đất từ 100 Ω trở lên "
           "dùng mô hình <b>hồ quang HIF chập chờn</b> quy đổi sang điện trở tương đương 60 Hz (hàm mô tả hai diode "
           "Emanuel + xác suất dẫn chập chờn 45% + dao động trở kháng tiếp xúc, trần 2,500 Ω); mỗi ca còn lấy mẫu "
           "<b>tải biến động độc lập theo từng vùng</b> (±30% 1σ), <b>trôi tải giữa pre/post</b> (0.8% theo vùng / "
           "1.5% theo điểm tải) và <b>nhiễu đo CT/PT thực tế</b> (sai số hệ thống tỉ số/góc pha, nhiễu ngẫu nhiên "
           "1% / 0.5° và sàn nhiễu cộng tính 0.5 A / 0.001 pu).</p><p>Dù sát thực tế hơn, đây vẫn là mô phỏng phasor "
           "60 Hz, chưa có quá độ điện từ EMTP, bão hòa lõi CT hay sóng hài từng chu kỳ (sóng hài được xét riêng ở "
           "LTspice mục 2b và Cảm biến HIF Tầng 1 / mục 2d).</p>")},
    {"id": "two-models", "cat": "project",
     "q": ("Why do the twelve-feeder pages show a higher accuracy on IEEE 123 than this report?",
           "Sao các trang mười hai lưới ghi độ chính xác trên IEEE 123 cao hơn báo cáo này?"),
     "a": ("<p>They are two different models on two different fault sets. This report's {acc} is the <b>zone "
           "classifier</b> of the main study: a GBDT on the readings of the ten named devices, scored on faults with "
           "intermittent arcing, per-zone load drift and CT/PT error. The twelve-feeder views (the model page, the "
           "Monitor and the Lab) show the <b>feeder-independent models</b>, a per-node GBDT and a graph network that read "
           "relative values at each device so they fit any feeder. Those were trained and cross-validated on a simpler "
           "fault set with plain resistive faults and no arc or CT/PT error model, which is easier, so their numbers are "
           "not compared with this one.</p><p>The summary page lists which number comes from which experiment: "
           "<a href=\"summary/#which-number\">summary, which number is which</a>.</p>",
           "<p>Đó là hai mô hình khác nhau trên hai bộ sự cố khác nhau. Con số {acc} của báo cáo này là <b>bộ phân loại "
           "vùng</b> của nghiên cứu chính: một GBDT đọc số đo của mười thiết bị có tên, chấm trên bộ sự cố có hồ quang "
           "chập chờn, tải trôi theo vùng và sai số CT/PT. Các phần mười hai lưới (trang Mô hình, Giám sát và Lab) dùng "
           "<b>mô hình độc lập lưới</b>, gồm GBDT theo nút và mạng đồ thị, đọc giá trị tương đối ở từng thiết bị nên lắp "
           "được vào lưới bất kỳ. Các mô hình này học và kiểm định chéo trên bộ sự cố đơn giản hơn, chỉ có sự cố điện trở "
           "thuần, không có mô hình hồ quang và sai số CT/PT, nên dễ hơn; vì vậy không so số của chúng với số này.</p>"
           "<p>Trang Tóm tắt có bảng con số nào từ thí nghiệm nào: "
           "<a href=\"summary/#which-number\">Tóm tắt, con số nào từ thí nghiệm nào</a>.</p>")},
    {"id": "run-it", "cat": "project",
     "q": ("How can I run it myself?",
           "Tôi tự chạy thử thế nào?"),
     "a": ("<p>Clone the repository, create a Python environment and install <code>requirements.txt</code>. Then "
           "<code>python run.py</code> runs the full study (6–8 minutes) and "
           "<code>python scripts/error_analysis.py</code> adds the error breakdown (about a minute). Both rebuild this "
           "page at the end. To run without installing anything, use the Kaggle notebook in "
           "<code>notebooks/</code>.</p>",
           "<p>Clone repo, tạo môi trường Python và cài <code>requirements.txt</code>. Sau đó "
           "<code>python run.py</code> chạy toàn bộ nghiên cứu (6–8 phút) và "
           "<code>python scripts/error_analysis.py</code> thêm phần phân tích lỗi (khoảng 1 phút). Cả hai đều tự "
           "dựng lại trang này khi chạy xong. Muốn chạy mà không cài gì thì dùng notebook Kaggle trong "
           "<code>notebooks/</code>.</p>")},
    {"id": "why-not-accuracy", "cat": "results", "needs_ea": True,
     "q": ("Why not just report accuracy? What do FNR and FPR mean here?",
           "Sao không chỉ báo accuracy? FNR và FPR ở đây nghĩa là gì?"),
     "a": ("<p>Accuracy ({acc}) hides <i>which</i> faults are missed and where the wrong answers go. The model "
           "always names one of 10 zones, so misses and false blames are counted per zone, one zone against the "
           "rest:</p><ul><li><b>FNR</b>: share of a zone's faults that were placed somewhere else.</li>"
           "<li><b>FPR</b>: share of other zones' faults that were blamed on this zone.</li></ul>"
           "<p>The worst FNR is {fnr_zone} at {fnr_max} and the worst FPR is {fpr_zone} at {fpr_max}; zones at the "
           "ends of the feeder stay at or below {leaf_fnr} FNR. The full table is in <a href='#errors'>the error analysis</a>.</p>",
           "<p>Accuracy ({acc}) che mất việc sự cố <i>nào</i> bị bỏ sót và câu trả lời sai rơi vào đâu. Mô hình luôn "
           "chọn 1 trong 10 vùng, nên bỏ sót và báo nhầm được tính theo từng vùng, một vùng so với phần còn lại:</p>"
           "<ul><li><b>FNR</b>: tỉ lệ sự cố của vùng đó bị đoán sang vùng khác.</li>"
           "<li><b>FPR</b>: tỉ lệ sự cố ở vùng khác bị đổ cho vùng này.</li></ul>"
           "<p>FNR cao nhất là {fnr_zone} với {fnr_max}, FPR cao nhất là {fpr_zone} với {fpr_max}; các vùng ở cuối "
           "tuyến có FNR không quá {leaf_fnr}. Bảng đầy đủ ở mục <a href='#errors'>Phân tích lỗi</a>.</p>")},
    {"id": "what-missed", "cat": "results", "needs_ea": True,
     "q": ("Which faults does the model miss most, and why?",
           "Mô hình hay bỏ sót loại sự cố nào, và tại sao?"),
     "a": ("<p><b>Weak intermittent arcing ground faults.</b> {slg_hi} of the {errors} errors ({slg_hi_share}) are "
           "ground faults at 200 Ω nominal or more. At 400 Ω the error rate is {err400} (only {r400} correct); for "
           "three-phase faults it is {err3ph}.</p>"
           "<p>The reason is physics: even as a linear 400 Ω resistor at nominal load, a fault on a 2.4 kV phase draws "
           "only {s2l_i400_123} (OpenDSS), {s2l_sh400_123} of the {s2l_head123} at the feeder head. Under the "
           "<b>intermittent arcing model</b>, ignition voltage and partial-cycle extinction push effective 60 Hz "
           "resistance even higher (up to 2,500 Ω), shrinking the 60 Hz fault current below natural <b>pre/post load "
           "drift</b> (0.8% zone / 1.5% spot) and <b>CT/PT noise + 0.5 A floor</b>. Heavier load makes it worse: the "
           "error rate is {load_lo} in the lightest third of load scenarios and {load_hi} in the heaviest third.</p>",
           "<p><b>Sự cố chạm đất một pha có hồ quang yếu và chập chờn.</b> {slg_hi} trên {errors} lỗi ({slg_hi_share}) "
           "là sự cố chạm đất từ 200 Ω danh định trở lên. Ở 400 Ω tỉ lệ sai là {err400} (chỉ đúng {r400}); với sự cố "
           "ba pha là {err3ph}.</p>"
           "<p>Lý do là vật lý: ngay cả khi là điện trở tuyến tính 400 Ω ở tải định mức, sự cố trên pha 2.4 kV chỉ tạo "
           "{s2l_i400_123} (OpenDSS), bằng {s2l_sh400_123} dòng {s2l_head123} ở đầu tuyến. Với <b>mô hình hồ quang "
           "chập chờn</b>, điện áp mồi và chu kỳ tắt/mồi đẩy điện trở tương đương 60 Hz cao hơn nữa (lên tới 2,500 Ω), "
           "làm dòng sự cố 60 Hz chìm dưới <b>trôi tải pre/post</b> (0.8% theo vùng / 1.5% theo điểm tải) và <b>nhiễu "
           "CT/PT + sàn 0.5 A</b>. Tải càng nặng càng khó: tỉ lệ sai là {load_lo} ở 1/3 kịch bản tải nhẹ nhất và "
           "{load_hi} ở 1/3 nặng nhất.</p>")},
    {"id": "where-wrong", "cat": "results", "needs_ea": True,
     "q": ("When the model is wrong, where does it point? Does that matter?",
           "Khi mô hình sai, nó đoán sang đâu? Điều đó có quan trọng không?"),
     "a": ("<p>Most stay on the same feeder path, though weak arcing faults can spill to other busy trunk zones. "
           "{same_path} of errors stay on the same path from the substation ({off1} off by exactly one zone, "
           "{upstream} leaning toward the substation); the largest confusion pair is {top_pair} ({top_n} faults). "
           "When an intermittent arc draws only a few amps, load drift and CT noise on other heavy-load branches can "
           "look just as large.</p><p>It matters because a wrong zone means the faulted section is not the one "
           "switched out, so re-closing or tie restoration could re-energize the fault. Real schemes guard against "
           "this by checking for fault current after each switching step; this study does not yet simulate those "
           "consequences.</p>",
           "<p>Phần lớn vẫn nằm trên cùng đường đi từ trạm ra, nhưng sự cố hồ quang rất yếu có thể lệch sang nhánh "
           "trục chính đông tải khác. {same_path} số lỗi nằm trên cùng đường từ trạm ({off1} lệch đúng 1 vùng, "
           "{upstream} lệch về phía trạm); cặp nhầm nhiều nhất là {top_pair} ({top_n} sự cố). Khi hồ quang chập chờn "
           "chỉ kéo vài ampe, trôi tải và nhiễu CT ở nhánh đông tải khác có biên độ tương đương.</p>"
           "<p>Điều này quan trọng vì đoán sai vùng nghĩa là đoạn bị cắt ra không phải đoạn đang sự cố, nên khi đóng "
           "lại hoặc cấp điện qua tie có thể đóng điện vào đúng chỗ sự cố. Hệ thống thật chặn việc này bằng cách "
           "kiểm tra dòng sự cố sau mỗi bước đóng cắt; nghiên cứu này chưa mô phỏng các hậu quả đó.</p>")},
    {"id": "fpi-bad", "cat": "results",
     "q": ("Why does the conventional method do so badly?",
           "Sao phương pháp truyền thống lại kém như vậy?"),
     "a": ("<p>Fault passage indicators flag when current exceeds a fixed pickup (here 2× peak load for phase "
           "current, plus a residual-current threshold for ground), and the fault is placed after the deepest "
           "flagged device. That works for three-phase and line-to-line faults ({fpi_3ph} and {fpi_ll} correct) but "
           "not for ground faults ({fpi_slg}):</p><ul><li>High-resistance and intermittent arcing faults stay below "
           "pickup, so on {fpi_none} of all faults no device flags at all.</li><li>Per-phase CT ratio/angle bias "
           "creates spurious residual current (3·I₀), and a bolted ground fault collapses that phase's voltage so "
           "single-phase loads beyond it drop out and downstream devices raise false ground flags ({bolted_fpi} "
           "correct at 0.01 Ω).</li></ul><p>Real schemes add directional elements, so this baseline is on the "
           "pessimistic side.</p>",
           "<p>Bộ chỉ báo dòng sự cố (FPI) bật cờ khi dòng vượt ngưỡng cố định (ở đây là 2 lần dòng tải đỉnh cho "
           "dòng pha, cộng một ngưỡng dòng dư cho chạm đất), rồi sự cố được xác định nằm sau thiết bị bật cờ xa "
           "nhất. Cách này tốt với sự cố ba pha và hai pha (đúng {fpi_3ph} và {fpi_ll}) nhưng kém với chạm đất "
           "({fpi_slg}):</p><ul><li>Sự cố điện trở cao và hồ quang chập chờn không vượt ngưỡng, nên ở {fpi_none} "
           "tổng số sự cố không thiết bị nào bật cờ.</li><li>Sai số tỉ số/góc pha riêng từng CT tạo dòng dư giả "
           "(3·I₀), và sự cố chạm đất trực tiếp làm sụp áp pha đó khiến tải một pha phía sau rớt ra, làm thiết bị "
           "phía dưới bật cờ chạm đất giả (chỉ đúng {bolted_fpi} ở 0.01 Ω).</li></ul>"
           "<p>Hệ thống thật có thêm phần tử định hướng, nên baseline này hơi bi quan.</p>")},
    {"id": "memorizing", "cat": "model",
     "q": ("How do you know the model is not memorizing the test data?",
           "Làm sao biết mô hình không “học thuộc” dữ liệu kiểm tra?"),
     "a": ("<p>Validation is grouped by fault bus (5-fold GroupKFold): every test fault sits on a bus the model "
           "never saw a fault at during training, so near-duplicate rows (same bus, different resistance) cannot "
           "leak into the test.</p><p>An early version scored almost perfectly with simple magnitude features (its "
           "result files were not kept), which was too good to be true: with only three fixed load levels the model "
           "had memorized “normal” current. Randomizing feeder-wide, independent per-zone (±30% 1σ), and per-spot "
           "demand, adding pre/post load drift, and re-sampling CT/PT bias per event removed those shortcuts and "
           "produced the realistic gap shown here ({acc_mag} with magnitudes only vs {acc} with full features).</p>",
           "<p>Kiểm định được chia nhóm theo bus sự cố (GroupKFold 5 phần): mọi sự cố dùng để kiểm tra nằm ở bus "
           "mà mô hình chưa từng thấy sự cố khi huấn luyện, nên các dòng gần giống nhau (cùng bus, khác điện trở) "
           "không lọt sang tập kiểm tra.</p><p>Phiên bản đầu gần như đúng tuyệt đối chỉ với đặc trưng biên độ đơn "
           "giản (file kết quả lần đó không được giữ lại), tốt đến mức đáng ngờ: chỉ có 3 mức tải cố định nên mô hình "
           "đã học thuộc dòng điện “bình thường”. Ngẫu nhiên hóa tải toàn tuyến, tải độc lập từng vùng (±30% 1σ), "
           "tải từng điểm, thêm trôi tải pre/post và lấy mẫu lại sai số CT/PT cho mỗi sự cố đã bịt các đường tắt đó "
           "và cho ra khoảng cách thực tế trên trang ({acc_mag} chỉ biên độ so với {acc} đủ đặc trưng).</p>")},
    {"id": "features", "cat": "model",
     "q": ("What does the model look at?",
           "Mô hình thực sự nhìn vào những gì?"),
     "a": ("<p>For each of the 10 devices: phase currents, residual (zero-sequence) current, phase voltages, and how "
           "much each changed from just before the fault to during it, plus the change in negative-sequence "
           "current. A recloser's event record holds all of these.</p><p>Instantaneous magnitudes alone (what a "
           "basic SCADA poll returns) give {acc_mag}. Adding the before/after change gives {acc}, and for 100 Ω "
           "ground faults lifts accuracy from {r100_mag} to {r100}. The classifier is gradient-boosted trees "
           "(scikit-learn HistGradientBoosting).</p>",
           "<p>Với mỗi thiết bị trong 10 thiết bị: dòng các pha, dòng dư (thứ tự không), điện áp các pha, và mức "
           "thay đổi của từng đại lượng từ ngay trước sự cố sang lúc sự cố, cộng thêm thay đổi dòng thứ tự nghịch. "
           "Bản ghi sự kiện của recloser có đủ các số này.</p><p>Chỉ dùng biên độ tức thời (thứ mà một lần hỏi vòng "
           "SCADA cơ bản trả về) đạt {acc_mag}. Thêm phần thay đổi trước/sau đạt {acc}, và với sự cố chạm đất "
           "100 Ω thì tăng từ {r100_mag} lên {r100}. Bộ phân loại là cây tăng cường gradient (HistGradientBoosting "
           "của scikit-learn).</p>")},
    {"id": "sensor-offline", "cat": "model",
     "q": ("What happens if a sensor stops reporting?",
           "Nếu một cảm biến ngừng gửi số liệu thì sao?"),
     "a": ("<p>During training one random device is blanked on {dropout} of the rows, so the model learns to cope. "
           "With any single device offline it still places {miss_lo}–{miss_hi} of faults correctly; the worst case "
           "is {miss_dev} offline ({miss_lo}).</p>",
           "<p>Khi huấn luyện, {dropout} số dòng bị xóa ngẫu nhiên số liệu của một thiết bị, nên mô hình học cách "
           "xoay xở. Khi bất kỳ một thiết bị nào mất tín hiệu, mô hình vẫn đoán đúng {miss_lo}–{miss_hi} số sự cố; "
           "trường hợp tệ nhất là mất {miss_dev} ({miss_lo}).</p>")},
    {"id": "not-sure", "cat": "model", "needs_ea": True,
     "q": ("What does “let the model say not sure” mean in practice?",
           "“Cho mô hình nói không chắc” nghĩa là gì trong thực tế?"),
     "a": ("<p>The model gives a probability for each zone. When the top probability is below a cutoff, the system "
           "does not act on the guess and the crew patrols as it does today. Wrong answers have a median confidence "
           "of {conf_wrong}, right ones {conf_right}, so a 0.95 cutoff defers {deferred} of faults, raises "
           "accuracy on the rest to {acc_kept}, and cuts errors from {errors} to {errors_kept} (−{err_cut}).</p>",
           "<p>Mô hình đưa ra xác suất cho từng vùng. Khi xác suất cao nhất thấp hơn ngưỡng, hệ thống không hành động "
           "theo dự đoán đó và đội sửa chữa đi tuần như hiện nay. Câu trả lời sai có độ tự tin trung vị "
           "{conf_wrong}, câu đúng là {conf_right}, nên với ngưỡng 0.95 hệ thống chuyển {deferred} số sự cố sang "
           "tuần tra tay, accuracy phần còn lại lên {acc_kept}, và số lỗi giảm từ {errors} xuống {errors_kept} "
           "(−{err_cut}).</p>")},
    {"id": "comtrade", "cat": "model", "needs_ct": True,
     "q": ("Can the model read real relay/recloser COMTRADE files?",
           "Mô hình có đọc được file COMTRADE thật từ rơ-le / recloser không?"),
     "a": ("<p>Yes — the ingestion pipeline is ready, though it has not yet been evaluated on utility field faults. "
           "<code>scripts/comtrade_ingest.py</code> reads standard IEEE C37.111 <code>.cfg</code>/<code>.dat</code> "
           "recordings in 3 steps: (1) scale channels using CT/PT ratios, (2) extract pre- and post-fault 1-cycle DFT "
           "phasors, and (3) output the exact feature tables expected by Tier-2, Transfer, Active-Grid and Tier-1 HIF "
           "models.</p><p>So far it passes <b>{ct_passed}/{ct_total}</b> checks: {ct_pub} public open-source COMTRADE "
           "samples from external grids plus {ct_sim} simulated round-trips (OpenDSS, LTspice and synthetic HIF, with "
           "{ct_dss_match}/{ct_dss_total} OpenDSS zone predictions matching direct simulation). Once real utility "
           "files are obtained, drop them straight into <code>python scripts/comtrade_ingest.py &lt;file_or_folder&gt;</code> "
           "(see <a href='#deep-comtrade'>§2e</a>).</p>",
           "<p>Có — đường ống đọc và đổi đặc trưng đã sẵn sàng, dù chưa kiểm chứng trên dữ liệu sự cố thực tế của "
           "điện lực. <code>scripts/comtrade_ingest.py</code> đọc bản ghi chuẩn IEEE C37.111 <code>.cfg</code>/<code>.dat</code> "
           "qua 3 bước: (1) đọc sóng và quy đổi tỉ số CT/PT, (2) tính phasor DFT 1 chu kỳ trước/sau sự cố, và (3) xuất "
           "đúng khuôn đặc trưng mà các mô hình Tier-2, Transfer, Active-Grid và Tier-1 HIF đang dùng.</p><p>Hiện đã kiểm "
           "thử đạt <b>{ct_passed}/{ct_total}</b>: {ct_pub} file mẫu công khai từ lưới ngoài và {ct_sim} bản ghi sóng "
           "mô phỏng vòng kín (OpenDSS, LTspice, hồ quang HIF mô phỏng; {ct_dss_match}/{ct_dss_total} ca OpenDSS khớp "
           "100% dự đoán trực tiếp). Khi xin được file thật, chỉ cần đưa vào lệnh "
           "<code>python scripts/comtrade_ingest.py &lt;file_hoac_thu_muc&gt;</code> (xem <a href='#deep-comtrade'>mục 2e</a>).</p>")},
    {"id": "not-all-restored", "cat": "restoration",
     "q": ("Why is not all healthy load restored?",
           "Sao không cấp điện lại được hết phần phụ tải còn lành?"),
     "a": ("<p>A tie can only carry what the other source and the long path can support. Every pickup is tested "
           "with a power flow and rejected if any node leaves {vmin}–{vmax} pu, a line exceeds its emergency "
           "rating, or the feeder stops being radial. On this 4.16 kV feeder voltage is the limit that binds; "
           "conductor current stays within its rating. Across the 10 cases the ties restored {kw_back} of the {kw_dark} kW left dark ({kw_share}); the "
           "rest waits for the repair.</p>",
           "<p>Một dao liên lạc chỉ mang được phần tải mà nguồn bên kia và đường dây dài chịu được. Mỗi lần nhận "
           "thêm tải đều được kiểm tra bằng tính trào lưu công suất và bị loại nếu có nút nào ra ngoài "
           "{vmin}–{vmax} pu, có đường dây vượt định mức khẩn cấp, hoặc lưới không còn hình tia. Trên tuyến 4.16 kV "
           "này, giới hạn quyết định là điện áp chứ không phải dòng điện. Qua 10 trường hợp, các tie cấp lại được "
           "{kw_back} trên {kw_dark} kW bị mất điện ({kw_share}); phần còn lại chờ sửa xong.</p>")},
    {"id": "outage-number", "cat": "restoration",
     "q": ("Where does the {kwmin}% outage reduction come from, and how far can I trust it?",
           "Con số giảm {kwmin}% mức mất điện từ đâu ra, tin được đến đâu?"),
     "a": ("<p>Customer outage is counted in kW·min: kW interrupted × minutes interrupted. The automated case "
           "assumes {t_auto} min to isolate and restore by tie, the manual case {t_man} min, and repair {t_rep} min. "
           "Zones are weighted by line length (faults per mile assumed equal). The saving ranges from {kwmin_lo} "
           "(fault in {kwmin_lo_zone}) to {kwmin_hi} (fault in {kwmin_hi_zone}).</p><p>The number moves directly "
           "with those time assumptions, so read it as an illustration; it is no forecast.</p>",
           "<p>Mức mất điện của khách hàng được tính bằng kW·phút: kW bị mất × số phút mất. Trường hợp tự động giả "
           "định {t_auto} phút để cô lập và cấp lại qua tie, thủ công {t_man} phút, sửa chữa {t_rep} phút. Các vùng "
           "được tính trọng số theo chiều dài đường dây (giả định số sự cố trên mỗi dặm như nhau). Mức tiết kiệm dao "
           "động từ {kwmin_lo} (sự cố ở {kwmin_lo_zone}) đến {kwmin_hi} (sự cố ở {kwmin_hi_zone}).</p><p>Con số "
           "thay đổi trực tiếp theo các giả định thời gian này, nên chỉ xem là minh họa, không phải dự báo.</p>")},
    {"id": "by-hour", "cat": "restoration", "needs_h": True,
     "q": ("Does the hour of the fault change how much load comes back?",
           "Giờ xảy ra sự cố có làm thay đổi lượng tải được cấp lại không?"),
     "a": ("<p>Yes. At night the feeder carries less load, so voltage drops less along the long tie paths and more of "
           "the dark load fits within limits. On a typical summer day the ties pick up {su_hi} of the healthy load left "
           "dark for a fault at {su_hi_t}, but only {su_lo} at {su_lo_t}; in winter it goes from {wi_hi} at {wi_hi_t} "
           "to {wi_lo} at {wi_lo_t}. Averaged over every hour of {h_year} it is {h_pct}, against {h_peak} when every "
           "fault is assumed to happen at peak load.</p><p>A tie closed at night must still be within limits when "
           "the morning load arrives, because the outage lasts until the repair ends ({h_hold} h). Planning for the "
           "highest load in that window lowers the yearly average to {h_held} and gives a smaller plan in {h_lower} "
           "of the hours.</p>",
           "<p>Có. Về đêm tuyến mang ít tải hơn, nên điện áp sụt ít hơn trên đường tie dài và nhiều phần tải bị mất "
           "điện hơn nằm được trong giới hạn. Vào một ngày hè điển hình, tie cấp lại được {su_hi} phần tải lành bị "
           "mất điện nếu sự cố lúc {su_hi_t}, nhưng chỉ {su_lo} nếu lúc {su_lo_t}; mùa đông từ {wi_hi} lúc {wi_hi_t} "
           "xuống {wi_lo} lúc {wi_lo_t}. Trung bình trên mọi giờ của năm {h_year} là {h_pct}, so với {h_peak} khi giả "
           "định mọi sự cố đều xảy ra lúc tải đỉnh.</p><p>Tie đóng lúc nửa đêm vẫn phải nằm trong giới hạn khi tải "
           "buổi sáng tăng lên, vì mất điện kéo dài tới khi sửa xong ({h_hold} giờ). Lập phương án cho mức tải cao "
           "nhất trong khoảng đó làm trung bình cả năm giảm còn {h_held}, và cho phương án nhỏ hơn ở {h_lower} số "
           "giờ.</p>")},
    {"id": "load-shape", "cat": "project", "needs_h": True,
     "q": ("Where does the hourly load come from, and what does it assume?",
           "Tải theo giờ lấy từ đâu, và giả định những gì?"),
     "a": ("<p>From PJM's hourly load for the AEP region (Kaggle dataset <i>Hourly Energy Consumption</i>, public "
           "domain). Each hour of {h_year} is divided by that year's peak, which gives a load level between "
           "{h_mult_min} and 1.00 (mean {h_mult_mean}); every spot load on the feeder is scaled by it.</p><p>It "
           "assumes that one regional shape stands in for every customer (a single feeder swings more than a whole "
           "utility region), that the IEEE nominal loads are the yearly peak, that the capacitors stay fixed as in "
           "the test case, and that the adjacent feeder behind the tie still has no load of its own. It is a "
           "simulation driven by a measured regional load curve.</p>",
           "<p>Từ tải theo giờ của PJM cho vùng AEP (bộ dữ liệu Kaggle <i>Hourly Energy Consumption</i>, phạm vi công "
           "cộng). Mỗi giờ của năm {h_year} được chia cho đỉnh của năm đó, cho ra mức tải từ {h_mult_min} tới 1.00 "
           "(trung bình {h_mult_mean}); mọi phụ tải trên tuyến được nhân với mức này.</p><p>Giả định: một hình dạng "
           "tải của cả vùng đại diện cho mọi khách hàng (một tuyến riêng lẻ dao động mạnh hơn cả vùng), tải danh định "
           "IEEE là đỉnh năm, tụ bù giữ cố định như trong mạch mẫu, và tuyến bên cạnh sau dao liên lạc vẫn không có "
           "tải riêng. Đây là mô phỏng chạy theo đường tải thật, không phải số đo trên một tuyến thật.</p>")},
    {"id": "next-steps", "cat": "limits",
     "q": ("What are the limitations, and what would you do next?",
           "Giới hạn là gì, và bước tiếp theo là gì?"),
     "a": ("<ul><li><b>False alarms in the main sweep:</b> the core 123-bus dataset holds only faulted cases (no-fault "
           "disturbances are evaluated separately in the active-grid §2c and two-tier HIF-Fusion §2d studies).</li>"
           "<li><b>60 Hz phasor domain limits:</b> the main sweep now models intermittent arcing HIFs (SLG ≥ 100 Ω) as "
           "an equivalent 60 Hz resistance with per-zone load drift and CT/PT bias, but still omits EMTP transients, "
           "CT core saturation, and waveform harmonics (harmonics are studied in LTspice §2b and the 15.36 kHz Tier-1 "
           "Edge HIF Sensor §2d).</li><li><b>Consequences of a wrong zone:</b> simulate re-closing onto the fault and "
           "add a fault-current check after each switching step.</li><li><b>Fairer baseline:</b> compare against fault "
           "indicators with directional elements.</li><li><b>Field data:</b> validate on real utility event records "
           "(beyond offline Tier-1 tests on real 22 kV VeHIF recordings).</li></ul>",
           "<ul><li><b>Báo động giả ở bộ lõi:</b> bộ dữ liệu 123-bus chính chỉ chứa các ca sự cố (nhiễu không sự cố "
           "NO_FAULT được đánh giá riêng ở lưới chủ động mục 2c và HIF-Fusion mục 2d).</li>"
           "<li><b>Giới hạn miền phasor 60 Hz:</b> bộ lõi nay đã mô phỏng hồ quang HIF chập chờn (SLG ≥ 100 Ω) qua "
           "điện trở tương đương 60 Hz cùng trôi tải theo vùng và sai số CT/PT, nhưng vẫn chưa có quá độ điện từ EMTP, "
           "bão hòa lõi CT hay sóng hài dạng sóng (sóng hài được xét riêng ở LTspice mục 2b và Cảm biến HIF Tầng 1 "
           "15.36 kHz mục 2d).</li><li><b>Hậu quả khi đoán sai vùng:</b> mô phỏng việc đóng lại vào chỗ sự cố và thêm "
           "bước kiểm tra dòng sự cố sau mỗi lần đóng cắt.</li><li><b>Baseline công bằng hơn:</b> so với bộ chỉ báo sự "
           "cố có phần tử định hướng.</li><li><b>Dữ liệu thực địa:</b> kiểm chứng bằng bản ghi sự kiện thật của công "
           "ty điện (mở rộng từ kiểm chứng ngoại tuyến Tầng 1 trên bản ghi VeHIF 22 kV thật).</li></ul>")},
]

# key: (English term, English definition, Vietnamese term, Vietnamese definition)
GLOSSARY = {
    "flisr": ("FLISR", "Fault Location, Isolation and Service Restoration: find the faulted section, switch it out, "
              "and bring power back to everyone else.",
              "FLISR", "Định vị sự cố, cô lập và khôi phục cấp điện: tìm đoạn hỏng, cắt nó ra, rồi cấp điện lại cho "
              "phần còn lại."),
    "recloser": ("Recloser / lockout", "A line breaker that trips on a fault and recloses a few times; if the fault "
                 "is still there it stays open (lockout).",
                 "Recloser / lockout", "Máy cắt trên đường dây, cắt khi có sự cố rồi tự đóng lại vài lần; nếu sự cố "
                 "vẫn còn thì mở hẳn (lockout)."),
    "zone": ("Zone", "The section of feeder between switching devices: the smallest piece that can be switched out.",
             "Vùng (vùng)", "Đoạn lưới nằm giữa các thiết bị đóng cắt: phần nhỏ nhất có thể cắt ra riêng."),
    "tie": ("Tie switch", "A normally-open switch that connects this feeder to another source to pick up load.",
            "Dao liên lạc (tie)", "Dao thường mở, khi đóng sẽ nối tuyến này với nguồn khác để nhận tải."),
    "fpi": ("FPI", "Fault passage indicator: flags when a current above a fixed pickup flows through it.",
            "FPI", "Bộ chỉ báo dòng sự cố đi qua: bật cờ khi có dòng vượt ngưỡng cố định chạy qua."),
    "types": ("SLG / LL / LLG / 3PH", "Fault types: single line-to-ground, line-to-line, double line-to-ground, "
              "three-phase.",
              "SLG / LL / LLG / 3PH", "Loại sự cố: một pha chạm đất, hai pha chạm nhau, hai pha chạm đất, ba pha."),
    "hif": ("High-impedance fault (HIF)", "A ground fault through a high-resistance contact (tree, dry soil, asphalt) "
            "that typically arcs intermittently and draws only a few amps. At 60 Hz it is hard to detect.",
            "Sự cố trở kháng cao (HIF)", "Sự cố chạm đất qua tiếp xúc điện trở lớn (cây, đất khô, nhựa đường), thường "
            "phát hồ quang chập chờn và chỉ kéo vài ampe nên rất khó phát hiện ở 60 Hz."),
    "arcing": ("Intermittent arcing model (R_eff)", "For simulated SLG ≥ 100 Ω, maps nominal resistance to an "
               "equivalent 60 Hz resistance using the Emanuel two-diode describing function k₁(γ), 45% intermittent "
               "conduction duty (0.35–0.85), and log-normal path jitter (capped at 2,500 Ω).",
               "Mô hình hồ quang chập chờn (R_eff)", "Với SLG ≥ 100 Ω mô phỏng, quy đổi điện trở danh định sang điện "
               "trở tương đương 60 Hz theo hàm mô tả hai diode Emanuel k₁(γ), xác suất dẫn chập chờn 45% (chu kỳ dẫn "
               "0.35–0.85) và dao động log-normal trở kháng tiếp xúc (trần 2,500 Ω)."),
    "loaddrift": ("Per-zone load & drift", "Each of the 10 zones draws its own load multiplier (1σ = 30%), and spot "
                  "loads drift slightly (0.8% zone / 1.5% spot) between pre- and post-fault snapshots while regulators "
                  "stay frozen.",
                  "Tải theo vùng & trôi tải", "Mỗi vùng trong 10 vùng lấy hệ số tải riêng (1σ = 30%), và tải điểm trôi "
                  "nhẹ (0.8% theo vùng / 1.5% theo điểm) giữa ảnh trước và sau sự cố khi nấc điều áp bị khóa."),
    "ctbias": ("CT/PT bias & noise floor", "Per-event systematic CT (1.5% / 0.8°) and PT (0.8% / 0.4°) calibration "
               "bias held fixed pre→post, plus 1% / 0.5° random error and a 0.5 A / 0.001 pu additive floor on "
               "energized phases.",
               "Sai số CT/PT & sàn nhiễu", "Sai số hệ thống riêng theo từng sự cố của CT (1.5% / 0.8°) và PT (0.8% / "
               "0.4°) giữ nguyên từ pre sang post, cộng nhiễu ngẫu nhiên 1% / 0.5° và sàn nhiễu 0.5 A / 0.001 pu trên "
               "pha có điện."),
    "pu": ("pu (per unit)", "A value divided by its nominal value: 1.00 pu voltage is exactly nominal.",
           "pu (đơn vị tương đối)", "Giá trị chia cho giá trị định mức: điện áp 1.00 pu là đúng định mức."),
    "c841": ("ANSI C84.1 Range A", "The US service-voltage band: 114–126 V on a 120 V base (0.95–1.05 pu).",
             "ANSI C84.1 Range A", "Dải điện áp cung cấp chuẩn của Mỹ: 114–126 V trên nền 120 V (0.95–1.05 pu)."),
    "radial": ("Radial", "Tree-shaped feeder with one path from the source to every load and no loops; feeder "
               "protection relies on it.",
               "Hình tia (radial)", "Lưới dạng cây, mỗi phụ tải chỉ có một đường từ nguồn và không có vòng kín; hệ "
               "thống bảo vệ dựa vào điều này."),
    "kwmin": ("kW·min", "Size of an outage: kW interrupted × minutes interrupted.",
              "kW·phút", "Mức mất điện: số kW bị mất × số phút mất."),
    "kft": ("kft", "Thousand feet of line (1 kft ≈ 305 m).",
            "kft", "Nghìn feet đường dây (1 kft ≈ 305 m)."),
    "fnr": ("FNR", "False negative rate of a zone: the share of its faults that were placed in another zone.",
            "FNR", "Tỉ lệ bỏ sót của một vùng: phần sự cố của vùng đó bị đoán sang vùng khác."),
    "fpr": ("FPR", "False positive rate of a zone: the share of other zones' faults that were blamed on it.",
            "FPR", "Tỉ lệ báo nhầm của một vùng: phần sự cố ở vùng khác bị đổ cho vùng này."),
    "precision": ("Precision", "When the model names this zone, how often it is right.",
                  "Precision", "Khi mô hình chọn vùng này, tỉ lệ chọn đúng là bao nhiêu."),
    "confusion": ("Confusion matrix", "Table of true zone (rows) against predicted zone (columns); cells off the "
                  "diagonal are mistakes.",
                  "Ma trận nhầm lẫn", "Bảng vùng thật (hàng) so với vùng dự đoán (cột); các ô ngoài đường chéo là "
                  "lỗi."),
    "grouped": ("Grouped cross-validation", "Testing only on buses the model never saw in training, so the score "
                "reflects new locations.",
                "Kiểm định chéo theo nhóm", "Chỉ kiểm tra trên các bus mô hình chưa thấy khi huấn luyện, nên điểm số "
                "phản ánh vị trí mới."),
    "confidence": ("Confidence", "The probability the model gives to the zone it picks (0 to 1).",
                   "Độ tự tin", "Xác suất mô hình gán cho vùng nó chọn (từ 0 đến 1)."),
    "loadmult": ("LoadMult (load level)", "One number that scales every load on the feeder: 1.00 is the IEEE nominal "
                 "load, taken here as the yearly peak; 0.50 is half of it.",
                 "LoadMult (mức tải)", "Một hệ số nhân cho mọi phụ tải trên tuyến: 1.00 là tải danh định IEEE, ở đây "
                 "coi là đỉnh năm; 0.50 là một nửa."),
    "dcoffset": ("DC offset", "When a fault starts, the current in an inductive circuit cannot jump, so the first "
                 "cycles are pushed to one side and decay to a normal sine. How much depends on the instant it starts.",
                 "DC lệch", "Khi sự cố bắt đầu, dòng trong mạch có điện cảm không thể nhảy ngay, nên vài chu kỳ đầu "
                 "bị lệch về một phía rồi tắt dần về sóng sin bình thường. Lệch nhiều hay ít tuỳ thời điểm bắt đầu."),
    "harmonic": ("Harmonic", "A part of a current at a multiple of 60 Hz (180 Hz is the 3rd). A clean sine has none; "
                 "an arc has many.",
                 "Sóng hài", "Phần của dòng điện ở bội số của 60 Hz (180 Hz là hài bậc 3). Sóng sin sạch không có; "
                 "hồ quang có nhiều."),
    "loadshape": ("Load shape", "Load hour by hour divided by its yearly peak: it says when load is high or low, and leaves out "
                  "how many MW. Here from PJM, AEP region.",
                  "Hình dạng tải", "Tải từng giờ chia cho đỉnh của năm: cho biết lúc nào tải cao hay thấp, không cho "
                  "biết bao nhiêu MW. Ở đây lấy từ PJM, vùng AEP."),
    "opendss": ("OpenDSS", "EPRI's open-source simulator for electric distribution systems.",
                "OpenDSS", "Phần mềm mô phỏng lưới phân phối điện mã nguồn mở của EPRI."),
    "comtrade": ("COMTRADE (IEEE C37.111)", "Standard fault-recording file saved by a protective relay or recloser: a "
                 ".cfg header (channels, CT/PT ratios, sample rate) and a .dat waveform file.",
                 "COMTRADE (IEEE C37.111)", "Định dạng file bản ghi sóng sự cố tiêu chuẩn của rơ-le bảo vệ hoặc "
                 "recloser: gồm file .cfg (tên kênh, tỉ số CT/PT, tần số lấy mẫu) và file .dat (dãy mẫu sóng)."),
    "edgehif": ("Edge HIF-Sensor (p_hif)", "A compact int8 detector (417 parameters, 504 bytes) running locally on "
                "15.36 kHz residual current behind a 4th-order Butterworth filter, outputting a persisted arc score "
                "p_hif ∈ [0, 1] per switch.",
                "Cảm biến hồ quang biên (p_hif)", "Bộ phát hiện int8 gọn nhẹ (417 tham số, 504 byte) chạy cục bộ trên "
                "dòng dư lấy mẫu 15.36 kHz qua mạch lọc Butterworth bậc 4, xuất ra điểm xác suất hồ quang p_hif ∈ [0, 1] "
                "tại mỗi dao."),
    "provenance": ("SHA-256 provenance", "A 64-character cryptographic fingerprint recorded for every result file when "
                   "its script runs, so any manual edit or missing file is caught automatically.",
                   "Chứng thực SHA-256", "Dấu vân tay mật mã 64 ký tự được ghi tự động cho từng file kết quả khi "
                   "script chạy xong, giúp phát hiện ngay mọi chỉnh sửa bằng tay hay file bị thiếu."),
}

# What the guide buddy says when a reader clicks a card, chart or table. The key is the
# element's data-x attribute; each field is (English, Vietnamese) and may use {name} fields.
EXPLAIN = {
    "tile-acc": {
        "title": ("Fault zone found", "Tìm đúng vùng sự cố"),
        "what": ("The share of simulated faults where the model named the right one of the 10 zones, tested on buses "
                 "it never saw in training.",
                 "Tỉ lệ sự cố mô phỏng mà mô hình chọn đúng 1 trong 10 vùng, kiểm tra trên các bus mô hình chưa từng thấy "
                 "khi huấn luyện."),
        "read": ("{acc} for the model against {acc_fpi} for conventional fault indicators. Higher is better; a blind "
                 "guess would get about 10%.",
                 "Mô hình đạt {acc}, bộ chỉ báo sự cố truyền thống đạt {acc_fpi}. Càng cao càng tốt; đoán mò chỉ được "
                 "khoảng 10%."),
        "why": ("A correct zone sends the crew to one section instead of the whole feeder, so power comes back sooner.",
                "Đoán đúng vùng thì đội sửa chữa chỉ cần tới một đoạn thay vì cả tuyến, nên có điện lại sớm hơn."),
    },
    "tile-patrol": {
        "title": ("Average crew patrol", "Quãng đường tuần tra trung bình"),
        "what": ("How much line a crew has to check, on average, to find the fault. A wrong zone is charged a "
                 "full-feeder patrol.",
                 "Trung bình đội sửa chữa phải kiểm tra bao nhiêu đường dây để tìm chỗ hỏng. Đoán sai vùng bị tính như "
                 "đi cả tuyến."),
        "read": ("{patrol_ml} kft with the model vs {patrol_none} kft with no fault location (1 kft ≈ 305 m). Lower "
                 "is better.",
                 "{patrol_ml} kft khi có mô hình so với {patrol_none} kft khi không định vị (1 kft ≈ 305 m). Càng thấp "
                 "càng tốt."),
        "why": ("Patrolling is a large part of every outage, especially at night or in a storm.",
                "Đi tuần chiếm phần lớn thời gian mỗi lần mất điện, nhất là ban đêm hoặc khi có bão."),
    },
    "tile-restore": {
        "title": ("Healthy load restored by ties", "Phụ tải lành được cấp lại qua tie"),
        "what": ("Load in healthy zones that goes dark only because it sits beyond the fault, then gets power back "
                 "through a tie switch from another source.",
                 "Phụ tải ở các vùng lành bị mất điện chỉ vì nằm phía sau chỗ sự cố, rồi được cấp điện lại qua dao "
                 "liên lạc từ nguồn khác."),
        "read": ("{kw_back} of {kw_dark} kW, summed over the 10 fault cases ({kw_share}). The rest waits for the "
                 "repair.",
                 "{kw_back} trên {kw_dark} kW, cộng qua 10 trường hợp sự cố ({kw_share}). Phần còn lại chờ sửa xong."),
        "why": ("Every kW picked up early is customers back in minutes instead of hours.",
                "Mỗi kW được cấp lại sớm là khách hàng có điện sau vài phút thay vì vài giờ."),
    },
    "tile-kwmin": {
        "title": ("Customer outage (kW·min)", "Mức mất điện khách hàng (kW·phút)"),
        "what": ("Outage size, kW interrupted × minutes interrupted, compared between automated and manual "
                 "switching.",
                 "Mức mất điện, tính bằng kW bị mất × số phút mất, so sánh giữa đóng cắt tự động và thủ công."),
        "read": ("−{kwmin}% means automation removes about half of the outage, assuming {t_auto} min automated, "
                 "{t_man} min manual and {t_rep} min repair.",
                 "−{kwmin}% nghĩa là tự động hóa giảm khoảng một nửa mức mất điện, với giả định tự động {t_auto} phút, "
                 "thủ công {t_man} phút, sửa chữa {t_rep} phút."),
        "why": ("It is the number a utility cares about, but it moves with the time assumptions, so read it as an "
                "illustration.",
                "Đây là con số công ty điện quan tâm, nhưng nó thay đổi theo giả định thời gian, nên chỉ xem là minh "
                "họa."),
    },
    "tile-faults": {
        "title": ("Faults simulated", "Số sự cố mô phỏng"),
        "what": ("Every fault simulated in OpenDSS: four fault types across the feeder's buses, nominal resistances "
                 "from 0.01 to 400 Ω with intermittent arcing HIFs from 100 Ω up, independent per-zone loading + "
                 "pre/post drift, and CT/PT bias + noise floor.",
                 "Toàn bộ sự cố mô phỏng trong OpenDSS: 4 loại sự cố trên các bus của tuyến, điện trở danh định từ "
                 "0.01 đến 400 Ω kèm hồ quang HIF chập chờn từ 100 Ω trở lên, tải biến động theo vùng + trôi tải "
                 "pre/post, và sai số CT/PT + sàn nhiễu."),
        "read": ("{faults} simulated faults in total. Most are line-to-ground (SLG), the most common fault on real feeders.",
                 "Tổng cộng {faults} sự cố mô phỏng. Phần lớn là chạm đất một pha (SLG), loại sự cố hay gặp nhất ngoài thực tế."),
        "why": ("A large, varied, realistic simulation dataset allows unseen-bus testing across easy and hard regimes.",
                "Dữ liệu mô phỏng lớn, đa dạng và sát thực tế giúp kiểm tra trung thực trên bus chưa thấy ở cả ca dễ lẫn ca khó."),
    },
    "health": {
        "title": ("Run checks", "Kiểm tra lần chạy"),
        "what": ("An automatic checklist built from the results every time the study runs.",
                 "Danh sách kiểm tra tự động, tạo từ kết quả mỗi lần chạy nghiên cứu."),
        "read": ("Pass = meets its limit, Watch = a known weak spot, Fail = fix before trusting the numbers.",
                 "Đạt = nằm trong giới hạn, Lưu ý = điểm yếu đã biết, Lỗi = phải sửa trước khi tin vào số liệu."),
        "why": ("Read it first: it tells you whether the rest of the page can be trusted.",
                "Nên đọc phần này trước: nó cho biết có nên tin phần còn lại của trang hay không."),
    },
    "chart-res": {
        "title": ("Accuracy vs fault resistance", "Độ chính xác theo điện trở sự cố"),
        "what": ("How often each method finds the right zone for line-to-ground faults, from a bolted fault (0.01 Ω) "
                 "to 400 Ω nominal (with intermittent arcing equivalent 60 Hz resistance active from 100 Ω upward).",
                 "Mỗi phương pháp đoán đúng vùng bao nhiêu với sự cố chạm đất một pha, từ chạm trực tiếp (0.01 Ω) tới "
                 "400 Ω danh định (có mô hình hồ quang chập chờn quy đổi 60 Hz từ 100 Ω trở lên)."),
        "read": ("One line per method; higher is better. At 100 Ω the model is at {r100} (FPI {r100_fpi}); at 400 Ω "
                 "under intermittent arcing + load drift it drops to {r400}. Hover a point for exact numbers.",
                 "Mỗi đường là một phương pháp; càng cao càng tốt. Ở 100 Ω mô hình đạt {r100} (FPI {r100_fpi}); ở 400 Ω "
                 "dưới hồ quang chập chờn + trôi tải độ chính xác giảm còn {r400}. Rê chuột vào điểm để xem số."),
        "why": ("Intermittent weak ground faults expose the physical ceiling of 60 Hz phasors and motivate the edge "
                "harmonic sensor in §2d.",
                "Sự cố chạm đất hồ quang yếu cho thấy giới hạn vật lý của pha 60 Hz và là lý do cần cảm biến sóng hài "
                "biên ở mục 2d."),
    },
    "table-type": {
        "title": ("Accuracy by fault type", "Độ chính xác theo loại sự cố"),
        "what": ("Accuracy split by fault type: three-phase, line-to-line, double line-to-ground and single "
                 "line-to-ground.",
                 "Độ chính xác chia theo loại sự cố: ba pha, hai pha, hai pha chạm đất và một pha chạm đất."),
        "read": ("Compare down each column. Fault indicators do well on 3PH and LL ({fpi_3ph}, {fpi_ll}) but poorly "
                 "on SLG ({fpi_slg}).",
                 "So sánh theo từng cột. Bộ chỉ báo sự cố tốt với 3PH và LL ({fpi_3ph}, {fpi_ll}) nhưng kém với SLG "
                 "({fpi_slg})."),
        "why": ("Ground faults are the most common, so weakness on SLG is weakness where it matters most.",
                "Chạm đất là loại hay gặp nhất, nên yếu ở SLG là yếu đúng chỗ quan trọng nhất."),
    },
    "chart-sensor": {
        "title": ("One sensor offline", "Mất một cảm biến"),
        "what": ("Accuracy when one of the 10 measuring devices stops reporting, one device at a time.",
                 "Độ chính xác khi một trong 10 thiết bị đo ngừng gửi số liệu, lần lượt từng thiết bị."),
        "read": ("Longer bar is better. The dashed line is accuracy with every sensor online ({acc}). The worst case "
                 "is {miss_dev} offline at {miss_lo}.",
                 "Thanh càng dài càng tốt. Đường nét đứt là độ chính xác khi đủ cảm biến ({acc}). Tệ nhất là mất "
                 "{miss_dev}, còn {miss_lo}."),
        "why": ("Field sensors fail or lose communication; a useful model has to degrade gracefully.",
                "Cảm biến ngoài hiện trường có lúc hỏng hoặc mất liên lạc; mô hình dùng được phải giảm chất lượng từ "
                "từ chứ không sập."),
    },
    "table-zone": {
        "needs_ea": True,
        "title": ("Misses and false blames per zone", "Bỏ sót và báo nhầm theo vùng"),
        "what": ("For each zone: how many of its faults were missed (FNR) and how often other zones' faults were "
                 "blamed on it (FPR).",
                 "Với mỗi vùng: bao nhiêu sự cố của nó bị bỏ sót (FNR) và bao nhiêu lần sự cố ở vùng khác bị đổ cho nó "
                 "(FPR)."),
        "read": ("Lower FNR and FPR are better. The worst FNR is {fnr_zone} at {fnr_max}; zones at the ends of the "
                 "feeder stay at or below {leaf_fnr}.",
                 "FNR và FPR càng thấp càng tốt. FNR cao nhất là {fnr_zone} với {fnr_max}; các vùng ở cuối tuyến không "
                 "quá {leaf_fnr}."),
        "why": ("Accuracy alone hides where the model fails; this table shows it is the busy zones near the "
                "substation.",
                "Accuracy một mình che mất chỗ mô hình sai; bảng này cho thấy đó là các vùng đông tải gần trạm."),
    },
    "heat": {
        "needs_ea": True,
        "title": ("Confusion matrix", "Ma trận nhầm lẫn"),
        "what": ("Every fault counted by its true zone (row) and the zone the model picked (column).",
                 "Mọi sự cố được đếm theo vùng thật (hàng) và vùng mô hình chọn (cột)."),
        "read": ("The gray diagonal is correct answers. Blue cells are mistakes, darker means more; the biggest is "
                 "{top_pair} ({top_n} faults).",
                 "Đường chéo xám là câu trả lời đúng. Ô xanh là lỗi, càng đậm càng nhiều; lớn nhất là {top_pair} "
                 "({top_n} sự cố)."),
        "why": ("Most mistakes cluster among the busy trunk zones ({same_path} on the same path, {off1} one zone off), "
                "while the weakest arcing HIFs can spill across branches.",
                "Phần lớn lỗi tập trung ở các vùng trục chính đông tải ({same_path} cùng đường từ trạm, {off1} lệch "
                "đúng 1 vùng), còn hồ quang yếu nhất có thể lệch sang nhánh khác."),
    },
    "chart-dir": {
        "needs_ea": True,
        "title": ("Where the wrong answers point", "Câu trả lời sai rơi vào đâu"),
        "what": ("Every wrong answer grouped by where the guess sits relative to the true zone in the feeder tree.",
                 "Mọi câu trả lời sai được nhóm theo vị trí của vùng đoán so với vùng thật trên cây lưới."),
        "read": ("{same_path} of errors stay on the same path ({off1} off by one zone, {upstream} toward the "
                 "substation); the rest fall on sibling or unrelated branches.",
                 "{same_path} số lỗi nằm trên cùng đường đi ({off1} lệch 1 vùng, {upstream} về phía trạm); phần còn "
                 "lại rơi vào vùng anh em hoặc nhánh khác."),
        "why": ("Knowing which way errors go tells an engineer what extra check to add before switching.",
                "Biết lỗi hay lệch về hướng nào giúp kỹ sư biết cần thêm bước kiểm tra gì trước khi đóng cắt."),
    },
    "table-defer": {
        "needs_ea": True,
        "title": ("Let the model say “not sure”", "Cho mô hình nói “không chắc”"),
        "what": ("What happens if low-confidence answers go to a manual patrol instead of being acted on.",
                 "Điều gì xảy ra nếu các câu trả lời có độ tự tin thấp được chuyển sang tuần tra tay thay vì hành động "
                 "theo."),
        "read": ("Each row is a cutoff. At 0.95, {deferred} of faults are deferred, accuracy on the rest rises to "
                 "{acc_kept}, and errors drop to {errors_kept}.",
                 "Mỗi hàng là một ngưỡng. Ở 0.95, {deferred} số sự cố được chuyển sang tuần tra tay, accuracy phần "
                 "còn lại tăng lên {acc_kept}, và số lỗi giảm còn {errors_kept}."),
        "why": ("A model that knows when it is unsure is safer to put in front of a real operator.",
                "Mô hình biết lúc nào mình không chắc thì an toàn hơn khi đưa cho điều độ viên thật dùng."),
    },
    "table-rest": {
        "title": ("Isolation and restoration", "Cô lập và khôi phục"),
        "what": ("One row per faulted zone: what was switched, how much healthy load came back, and whether every "
                 "limit held.",
                 "Mỗi hàng là một vùng bị sự cố: đã đóng cắt gì, cấp lại được bao nhiêu tải lành, và mọi giới hạn có "
                 "được giữ không."),
        "read": ("Status should be ✓ on every row. Voltage must stay within {vmin}–{vmax} pu; “Still dark” is load "
                 "that could not be picked up within limits.",
                 "Mọi hàng nên có ✓. Điện áp phải nằm trong {vmin}–{vmax} pu; “Vẫn mất điện” là phần tải không thể "
                 "cấp lại mà vẫn giữ giới hạn."),
        "why": ("Restoring power is only useful if it does not overload a line or push voltage out of range.",
                "Cấp điện lại chỉ có ích khi không làm quá tải đường dây hay đẩy điện áp ra ngoài giới hạn."),
    },
    "chart-dc": {
        "needs_sp": True,
        "title": ("Fault current in the first cycles", "Dòng sự cố trong vài chu kỳ đầu"),
        "what": ("LTspice waveform of a bolted fault at bus {sp_bus}, from a circuit whose resistance and inductance come "
                 "from the OpenDSS feeder model. The two lines are the same fault starting at two different instants.",
                 "Dạng sóng LTspice của sự cố trực tiếp tại bus {sp_bus}, từ mạch có điện trở và điện cảm lấy từ mô hình "
                 "OpenDSS. Hai đường là cùng một sự cố bắt đầu ở hai thời điểm khác nhau."),
        "read": ("The solid line starts at the worst instant: it is pushed to one side at first (the DC offset) and "
                 "settles around zero within a few cycles. The dashed line starts at the instant with no offset.",
                 "Đường liền bắt đầu ở thời điểm xấu nhất: lúc đầu bị đẩy lệch về một phía (DC lệch) rồi dần cân lại "
                 "quanh 0 sau vài chu kỳ. Đường đứt bắt đầu ở thời điểm không có lệch."),
        "why": ("The first peak, {sp_pk} A instead of {sp_pk0} A, is what CTs, breakers and the ADC must survive; the "
                "phasor study only sees the steady {sp_rms} A.",
                "Đỉnh đầu tiên, {sp_pk} A thay vì {sp_pk0} A, là mức CT, máy cắt và ADC phải chịu; nghiên cứu theo pha "
                "chỉ thấy dòng ổn định {sp_rms} A."),
    },
    "chart-arc": {
        "needs_sp": True,
        "title": ("Arcing fault vs linear resistance", "Sự cố có hồ quang so với điện trở tuyến tính"),
        "what": ("Two cycles of a ground-fault current at bus {sp_bus}: an arcing fault (two-diode Emanuel model) and "
                 "a reference linear {hif_hi_r} Ω resistor, matched to the same RMS current.",
                 "Hai chu kỳ dòng chạm đất tại bus {sp_bus}: sự cố có hồ quang (mô hình hai diode Emanuel) và điện trở "
                 "tuyến tính tham chiếu {hif_hi_r} Ω, chỉnh cho cùng dòng hiệu dụng."),
        "read": ("The arc stays at zero until the voltage passes the arc voltage, then jumps: flat gaps near each zero "
                 "crossing, steeper flanks. The linear resistor gives a clean sine.",
                 "Hồ quang đứng ở 0 cho tới khi điện áp vượt điện áp hồ quang rồi mới nhảy lên: có đoạn phẳng gần mỗi "
                 "lần qua 0 và sườn dốc hơn. Điện trở tuyến tính cho sóng sin sạch."),
        "why": ("The main 60 Hz sweep captures the fundamental-current drop and intermittency via R_eff, but these "
                "zero-crossing gaps create harmonics ({hif_h3} 3rd at {hif_hi_r} Ω) that only a time-domain sensor "
                "(§2d / Tier 1) sees.",
                "Mô phỏng 60 Hz chính đã phản ánh suy giảm thành phần cơ bản và tính chập chờn qua R_eff, nhưng các "
                "đoạn phẳng qua 0 này tạo sóng hài ({hif_h3} hài bậc 3 ở {hif_hi_r} Ω) mà chỉ cảm biến miền thời gian "
                "(mục 2d / Tầng 1) mới thấy."),
    },
    "table-arc": {
        "needs_sp": True,
        "title": ("What changes with an arc", "Hồ quang làm thay đổi gì"),
        "what": ("For each fault resistance, an arc and a fixed resistance with the same RMS current, compared.",
                 "Với mỗi điện trở sự cố, so sánh hồ quang và điện trở cố định có cùng dòng hiệu dụng."),
        "read": ("Percent rows are the arc's 60 Hz part and harmonics; the last two rows compare the fault current with "
                 "the {sp_ipre} A load at the feeder head and with one ADC count ({sp_apc} A).",
                 "Các hàng phần trăm là thành phần 60 Hz và sóng hài của hồ quang; hai hàng cuối so dòng sự cố với dòng "
                 "tải {sp_ipre} A ở đầu tuyến và với một mức ADC ({sp_apc} A)."),
        "why": ("At {hif_hi_r} Ω the fault is {hif_hi_share} of the load and spans {hif_hi_counts} ADC counts: small "
                "whatever its shape.",
                "Ở {hif_hi_r} Ω dòng sự cố bằng {hif_hi_share} dòng tải và chỉ chiếm {hif_hi_counts} mức ADC: nhỏ, dù "
                "dạng sóng thế nào."),
    },
    "chart-hour": {
        "needs_h": True,
        "title": ("Restored load by hour of day", "Tải được cấp lại theo giờ trong ngày"),
        "what": ("For a fault at each hour of a typical summer or winter day of {h_year}: the share of the healthy load "
                 "left dark that the ties pick up.",
                 "Với sự cố ở từng giờ của một ngày hè hoặc ngày đông điển hình năm {h_year}: phần trăm tải lành bị "
                 "mất điện mà tie cấp lại được."),
        "read": ("Solid lines check the limits at the fault hour. Dashed lines also require the plan to hold for the "
                 "next {h_hold} h, until the repair ends, so they never sit above the solid line. Hover an hour for the "
                 "exact values.",
                 "Đường liền kiểm tra giới hạn đúng giờ sự cố. Đường đứt còn đòi phương án giữ được thêm {h_hold} giờ "
                 "tới khi sửa xong, nên không bao giờ nằm trên đường liền. Rê chuột vào một giờ để xem số chính xác."),
        "why": ("Load is lower at night, so more can be restored then; but a plan made at 3 a.m. must survive the "
                "morning rise.",
                "Về đêm tải thấp hơn nên cấp lại được nhiều hơn; nhưng phương án lập lúc 3 giờ sáng phải chịu được lúc "
                "tải tăng vào buổi sáng."),
    },
    "heat-hour": {
        "needs_h": True,
        "title": ("Faulted zone × hour", "Vùng sự cố × giờ"),
        "what": ("One row per faulted zone that leaves healthy load dark, one column per hour of the fault, for summer "
                 "and for winter.",
                 "Mỗi hàng là một vùng sự cố làm mất điện phần tải lành phía sau, mỗi cột là một giờ xảy ra sự cố, cho "
                 "mùa hè và mùa đông."),
        "read": ("Darker cells mean a larger share of that zone's dark load comes back. A row that keeps one colour "
                 "all day is limited by the network, not by the load level.",
                 "Ô càng đậm thì phần tải bị mất điện của vùng đó được cấp lại càng nhiều. Hàng giữ một màu cả ngày là "
                 "bị giới hạn bởi lưới, không phải bởi mức tải."),
        "why": ("It shows which faults gain from low load and which do not; {h_flips_en} sit right at the voltage "
                "limit.",
                "Cho thấy sự cố nào được lợi khi tải thấp và sự cố nào không; {h_flips_vi} nằm sát giới hạn điện áp."),
    },
    "table-reasons": {
        "needs_h": True,
        "title": ("Why options were rejected", "Vì sao phương án bị loại"),
        "what": ("The average number of rejected power-flow checks per fault hour, by the limit that failed, summed over "
                 "the 10 fault zones.",
                 "Số lần tính trào lưu bị loại trung bình ở mỗi giờ sự cố, theo giới hạn bị vi phạm, cộng cho 10 vùng "
                 "sự cố."),
        "read": ("Compare the columns: the limit that fails most often is the one that stops more load from coming "
                 "back. One check can fail for more than one reason.",
                 "So các cột: giới hạn bị vi phạm nhiều nhất là thứ cản việc cấp lại thêm tải. Một lần kiểm tra có thể "
                 "bị loại vì nhiều lý do."),
        "why": ("It points to the upgrade that would help: voltage support, or stronger lines.",
                "Cho biết nên nâng cấp gì: hỗ trợ điện áp, hay đường dây lớn hơn."),
    },
    "oneline": {
        "title": ("One-line diagram", "Sơ đồ một sợi"),
        "what": ("The feeder as an engineering one-line diagram, drawn in AutoCAD from the same data as the study: every "
                 "line, switch, tie, regulator and capacitor, with the 10 zones in colour.",
                 "Tuyến vẽ thành sơ đồ một sợi kỹ thuật bằng AutoCAD, từ cùng dữ liệu với nghiên cứu: mọi đường dây, "
                 "dao, dao liên lạc, bộ điều áp và tụ bù, với 10 vùng tô màu."),
        "read": ("Heavy lines are 3-phase, light lines 1-phase, dashed lines underground cable. Filled squares are "
                 "normally-closed switches, hollow squares normally-open ties, R is the feeder-head recloser.",
                 "Nét đậm là 3 pha, nét mảnh là 1 pha, nét đứt là cáp ngầm. Ô vuông đặc là dao thường đóng, ô vuông "
                 "rỗng là dao liên lạc thường mở, R là recloser đầu tuyến."),
        "why": ("It is the kind of drawing an engineer works from: where each zone's switches sit on the circuit.",
                "Đây là loại bản vẽ kỹ sư dùng để làm việc: dao của từng vùng nằm ở đâu trên mạch."),
    },
    "table-zones": {
        "title": ("Feeder zones", "Các vùng của tuyến"),
        "what": ("The 10 sections the feeder is split into by its switching devices.",
                 "10 đoạn mà tuyến được chia ra bởi các thiết bị đóng cắt."),
        "read": ("Each row gives the device that feeds the zone, the zone above it, its load and its line length.",
                 "Mỗi hàng cho biết thiết bị cấp điện cho vùng, vùng phía trên, phụ tải và chiều dài đường dây."),
        "why": ("Everything on this page is counted per zone, so this is the map for reading the rest.",
                "Mọi số liệu trên trang đều tính theo vùng, nên đây là bản đồ để đọc các phần còn lại."),
    },
    "map3d": {
        "title": ("3D feeder model", "Mô hình lưới 3D"),
        "what": ("The whole IEEE 123-bus feeder built from the study's own data: lines colored by zone, poles, "
                 "switches, ties, regulators, capacitors, and one column per load.",
                 "Toàn bộ lưới IEEE 123-bus dựng từ chính dữ liệu của nghiên cứu: đường dây tô màu theo vùng, cột "
                 "điện, dao đóng cắt, dao liên lạc, bộ điều áp, tụ bù, và mỗi phụ tải là một cột."),
        "read": ("Drag to rotate, scroll or pinch to zoom. Taller columns are bigger loads; thicker lines carry "
                 "more phases. Click a zone, switch or column to have it explained, or press 10s HIF → FLISR to "
                 "watch all 6 self-healing steps with animated forward and reversed tie back-feed pulses.",
                 "Kéo để xoay, cuộn chuột hoặc chụm hai ngón để phóng to. Cột càng cao là tải càng lớn; đường dây "
                 "càng dày là càng nhiều pha. Nhấp vào vùng, dao hay cột tải để xem giải thích, hoặc bấm 10s HIF → "
                 "FLISR để xem trọn 6 bước tự phục hồi kèm xung dòng điện cấp xuôi và đổi hướng qua dao liên lạc."),
        "why": ("Every number on this page is counted per zone, so seeing where each zone sits makes the rest "
                "easier to read.",
                "Mọi con số trên trang đều tính theo vùng, nên thấy được mỗi vùng nằm ở đâu giúp đọc phần còn lại dễ "
                "hơn."),
    },
    "table-transfer": {
        "needs_tr": True,
        "title": ("Cross-feeder transfer & active-grid GNN", "Chuyển lưới & GNN trên lưới có DER / vòng kín"),
        "what": ("Fault-zone accuracy when models trained ONLY on IEEE 123-bus (4.16 kV, 10 switches) are tested on "
                 "IEEE 123-bus and transferred unchanged to unseen IEEE 34-bus (24.9 kV, 7 switches) and underground "
                 "delta IEEE 37-bus (4.8 kV, 10 switches), first on passive radial graphs and then on active grids "
                 "with 0–50% inverter DER, reconfiguration/loops, HIFs and non-fault switching transients.",
                 "Độ chính xác tìm vùng khi các mô hình CHỈ học trên IEEE 123-bus (4.16 kV, 10 dao) được kiểm tra trên "
                 "123-bus và thử thẳng sang IEEE 34-bus (24.9 kV, 7 dao) cùng lưới cáp ngầm delta IEEE 37-bus (4.8 kV, "
                 "10 dao) chưa từng thấy, từ lưới hình tia thụ động tới lưới hiện đại có 0–50% điện mặt trời DER, đổi "
                 "cấu trúc/vòng kín, sự cố trở kháng cao và quá độ đóng cắt không phải sự cố."),
        "read": ("On passive radial 34-bus, per-node GBDT ({tr_p3_gbdt}) and tree GNN ({tr_p3_gnn}) both transfer "
                 "zero-shot above FPI ({tr_p3_fpi}). On active grids with DER and loops, FPI drops to {ag_fpi123} "
                 "(123-bus) and {ag_fpi34} (34-bus), while bidirectional ActiveGridGATv2 leads on 123-bus ({ag_gat123} "
                 "vs {ag_gbdt123}, cutting false trips in half to {ag_gat123_fpr}) and at 20% few-shot on 34-bus "
                 "({ag_gat34_fs20} vs {ag_gbdt34_fs20}).{tr37_explain_en}",
                 "Trên lưới hình tia thụ động 34-bus, cả GBDT theo nút ({tr_p3_gbdt}) và GNN cây ({tr_p3_gnn}) đều "
                 "chuyển lưới zero-shot vượt xa FPI ({tr_p3_fpi}). Trên lưới có DER và vòng kín, FPI sụp xuống "
                 "{ag_fpi123} (123-bus) và {ag_fpi34} (34-bus), còn ActiveGridGATv2 hai chiều dẫn đầu trên 123-bus "
                 "({ag_gat123} so với {ag_gbdt123}, giảm một nửa báo động giả còn {ag_gat123_fpr}) và ở chế độ tinh "
                 "chỉnh 20% trên 34-bus ({ag_gat34_fs20} so với {ag_gbdt34_fs20}).{tr37_explain_vi}"),
        "why": ("Testing across three different feeders (including ungrounded delta cables) shows both where relative "
                "graph features generalize and where grounding physics sets a hard boundary.",
                "Kiểm tra trên cả ba lưới khác nhau (gồm cả cáp ngầm delta không nối đất) cho thấy rõ nơi đặc trưng "
                "đồ thị tương đối tổng quát hóa được và nơi vật lý nối đất tạo ra giới hạn cứng."),
    },
    "chart-active-grid": {
        "needs_tr": True,
        "title": ("Active grid: Per-node GBDT vs ActiveGridGATv2", "Lưới chủ động: GBDT theo nút vs ActiveGridGATv2"),
        "what": ("Paired comparison of Per-node GBDT against bidirectional ActiveGridGATv2 on active feeders with "
                 "0–50% inverter DER, reconfigured/looped paths, high-impedance SLG, and non-fault switching events.",
                 "So sánh cặp giữa GBDT theo nút và ActiveGridGATv2 hai chiều trên lưới chủ động có 0–50% DER nghịch lưu, "
                 "đổi cấu trúc/vòng kín, SLG trở kháng cao và sự kiện không phải sự cố."),
        "read": ("Blue bars are GATv2, grey bars are GBDT. GATv2 leads on active 123-bus ({ag_gat123} vs {ag_gbdt123}), "
                 "halves false trips ({ag_gbdt123_fpr} → {ag_gat123_fpr}), and leads on 34-bus with 20% few-shot "
                 "({ag_gat34_fs20} vs {ag_gbdt34_fs20}); zero-shot on 34-bus is weaker for GATv2 ({ag_gat34_zs} vs {ag_gbdt34_zs}).",
                 "Thanh xanh là GATv2, thanh xám là GBDT. GATv2 dẫn đầu trên 123-bus chủ động ({ag_gat123} vs {ag_gbdt123}), "
                 "giảm một nửa báo giả ({ag_gbdt123_fpr} → {ag_gat123_fpr}) và thắng ở 34-bus tinh chỉnh 20% "
                 "({ag_gat34_fs20} vs {ag_gbdt34_fs20}); riêng zero-shot 34-bus thì GATv2 yếu hơn ({ag_gat34_zs} vs {ag_gbdt34_zs})."),
        "why": ("Shows clearly when message passing on the zone graph helps (bidirectional DER/loops and few-shot adaptation) "
                "and where a local per-node tree is still steadier (zero-shot under large load steps).",
                "Cho thấy rõ khi nào truyền tin trên đồ thị giúp ích (DER hai chiều/vòng kín và tinh chỉnh ít mẫu) và khi nào "
                "cây theo từng nút vẫn ổn định hơn (zero-shot trước bước nhảy tải lớn)."),
    },
    "chart-ieee37": {
        "needs_tr": True,
        "title": ("IEEE 37-bus breakdown (underground ungrounded delta)", "Phân rã IEEE 37-bus (cáp ngầm delta không nối đất)"),
        "what": ("Separates zero-shot transfer on underground 4.8 kV ungrounded delta IEEE 37-bus into phase faults "
                 "(3PH/LL/LLG), ground faults (SLG), 20% few-shot, and in-domain 5-fold CV.",
                 "Tách kết quả chuyển giao trên lưới cáp ngầm 4.8 kV delta không nối đất IEEE 37-bus theo sự cố pha "
                 "(3PH/LL/LLG), chạm đất (SLG), tinh chỉnh 20% và học tại chỗ CV 5 phần."),
        "read": ("Frozen 123-bus models still clear 90%+ on 37-bus phase faults ({tr_p37_gbdt_ph} GBDT, {tr_p37_gnn_ph} GNN) "
                 "but break on ungrounded SLG ({tr_p37_gbdt_slg} / {tr_p37_gnn_slg}); in-domain training recovers to "
                 "{tr_p37_gbdt_ub} / {tr_p37_gnn_ub}.",
                 "Mô hình giữ nguyên từ 123-bus vẫn đạt trên 90% cho sự cố pha 37-bus ({tr_p37_gbdt_ph} GBDT, {tr_p37_gnn_ph} GNN) "
                 "nhưng gãy ở chạm đất SLG không nối đất ({tr_p37_gbdt_slg} / {tr_p37_gnn_slg}); học tại chỗ phục hồi lên "
                 "{tr_p37_gbdt_ub} / {tr_p37_gnn_ub}."),
        "why": ("Pinpoints the exact physics behind the IEEE 37-bus zero-shot failure: ungrounded capacitive SLG current "
                "and neutral voltage shift do not exist in grounded 4-wire training data.",
                "Chỉ đúng nguyên nhân vật lý khiến zero-shot trên IEEE 37-bus thất bại: dòng chạm đất điện dung và dịch "
                "chuyển điện áp trung tính không tồn tại trong dữ liệu huấn luyện lưới 4 dây nối đất."),
    },
    "chart-hif-clean": {
        "title": ("Clean-60 Hz HIF-Fusion: 60 Hz only vs +504 B Edge", "HIF-Fusion 60 Hz sạch: 60 Hz thuần vs +Edge 504 B"),
        "what": ("Visual paired comparison of the clean-60 Hz two-tier HIF-Fusion study across passive/active 400 Ω SLG, "
                 "active 34-bus 1–10 kΩ zero-shot, and active 123-bus NO_FAULT false-alarm rate.",
                 "Biểu đồ đối chứng cặp của bản HIF-Fusion 60 Hz sạch trên SLG 400 Ω thụ động/chủ động, 1–10 kΩ zero-shot "
                 "34-bus và tỉ lệ báo động giả NO_FAULT trên 123-bus chủ động."),
        "read": ("Grey bars are 60 Hz phasors alone; green bars add the 504 B int8 Edge HIF signal on the same events. "
                 "On accuracy rows higher is better; on NO_FAULT FPR lower is better.",
                 "Thanh xám là 60 Hz thuần; thanh xanh lá là khi ghép thêm tín hiệu Edge HIF 504 B trên cùng sự kiện. "
                 "Ở hàng độ chính xác càng cao càng tốt; ở hàng FPR báo giả càng thấp càng tốt."),
        "why": ("Shows at a glance how high-frequency arc harmonics lift 400 Ω accuracy and cut NO_FAULT false alarms "
                "in the clean baseline before Branch-10 realistic noise is added below.",
                "Cho thấy trực quan cách sóng hài hồ quang tần số cao nâng độ chính xác 400 Ω và giảm báo giả NO_FAULT "
                "ở bản sạch trước khi đưa nhiễu thực tế Nhánh 10 vào bên dưới."),
    },
    "chart-hif-realistic": {
        "title": ("Branch-10 Realistic HIF-Fusion: Before vs After +Edge", "HIF-Fusion thực tế Nhánh 10: Trước vs Sau khi ghép +Edge"),
        "what": ("Paired comparison under Branch-10 realistic intermittent arcing, per-zone load drift, and CT/PT noise "
                 "comparing Realistic 60 Hz alone (grey) against Realistic + 504 B Edge (orange).",
                 "Biểu đồ đối chứng cặp dưới hồ quang chập chờn, trôi tải theo vùng và nhiễu CT/PT Nhánh 10, so sánh "
                 "60 Hz thực tế (xám) với Thực tế + Edge 504 B (cam)."),
        "read": ("Each row shows the paired recovery on identical high-impedance events (400 Ω on 123-bus and passive "
                 "34-bus; 1–10 kΩ on active 34-bus) with the percentage-point gain printed beside each orange bar.",
                 "Mỗi hàng cho thấy mức hồi phục đối chứng trên cùng sự cố trở kháng cao (400 Ω trên 123-bus và 34-bus "
                 "thụ động; 1–10 kΩ trên 34-bus chủ động) kèm mức tăng điểm phần trăm bên cạnh thanh cam."),
        "why": ("Tests whether the 504 B Edge sensor still rescues weak arcing faults when both tiers face realistic "
                "intermittent attenuation and CT/PT errors (simulation upper bound).",
                "Kiểm chứng xem cảm biến biên 504 B có còn cứu được sự cố hồ quang yếu khi cả hai tầng đều chịu suy giảm "
                "chập chờn và nhiễu CT/PT thực tế (vẫn là cận trên mô phỏng)."),
    },
    "table-bus-stage": {
        "needs_tr": True,
        "title": ("Stage 2: from zone down to bus", "Stage 2: từ vùng xuống tới từng bus"),
        "what": ("Inside the predicted zone, ranking individual buses by 3-phase Takagi reactance (using OpenDSS 3×3 "
                 "line impedances, zero training) versus a bus-graph GNN and random selection.",
                 "Bên trong vùng dự đoán, xếp hạng từng bus bằng phương pháp điện kháng Takagi 3 pha (dùng ma trận "
                 "đường dây 3×3 của OpenDSS, không cần học) so với mạng GNN đồ thị bus và chọn ngẫu nhiên."),
        "read": ("Physics beats ML on grounded overhead feeders: Takagi reactance reaches {tr_b123_top1} top-1 / "
                 "{tr_b123_top3} top-3 on 123-bus (vs {tr_b123_rand3} random top-3) and {tr_b34_top1} / {tr_b34_top3} "
                 "on 34-bus (vs {tr_b34_rand3}). Confused buses sit at the same electrical distance (ΔX₁ ≈ 0 Ω).{b37_explain_en}",
                 "Ở lưới trên không nối đất, vật lý thắng ML: điện kháng Takagi đạt {tr_b123_top1} top-1 / "
                 "{tr_b123_top3} top-3 trên 123-bus (ngẫu nhiên top-3 là {tr_b123_rand3}) và {tr_b34_top1} / "
                 "{tr_b34_top3} trên 34-bus (ngẫu nhiên {tr_b34_rand3}). Các bus bị nhầm có cùng khoảng cách điện "
                 "(ΔX₁ ≈ 0 Ω).{b37_explain_vi}"),
        "why": ("Naming the top-3 candidate buses cuts crew search inside a multi-lateral zone while showing "
                "the physical observability limit of boundary-only sensors.",
                "Chỉ ra top-3 bus khả nghi giúp thu hẹp phạm vi tìm kiếm trong vùng nhiều nhánh, đồng thời chỉ rõ "
                "giới hạn quan sát vật lý khi chỉ đặt cảm biến ở đầu vùng."),
    },
    "table-conformal": {
        "needs_tr": True,
        "title": ("Split Conformal Prediction: pre-registered vs post-hoc", "Split Conformal Prediction: đăng ký trước so với kiểm tra sau"),
        "what": ("A conformal set lists every zone (or NO_FAULT) the model cannot rule out, sized so that it holds the "
                 "true answer for 95% of events. A one-label set is the only case where switching could be automatic; "
                 "anything larger goes to an operator. Rows compare the pre-registered score with a randomized APS "
                 "score tried afterwards on the same probabilities.",
                 "Tập conformal liệt kê mọi vùng (hoặc NO_FAULT) mà mô hình chưa loại được, chọn cỡ sao cho chứa đáp án "
                 "đúng ở 95% số ca. Chỉ khi tập có 1 nhãn mới có thể tự đóng cắt; tập lớn hơn thì chuyển cho điều độ "
                 "viên. Các hàng so cách tính đã đăng ký trước với APS ngẫu nhiên thử sau trên cùng xác suất."),
        "read": ("Pre-registered APS: {ag_conf123_cov} coverage but {ag_pd_size} labels per set, so only "
                 "{ag_pd_single} of events get one label. Randomized APS: {ag_pr_cov} coverage with {ag_pr_size} labels "
                 "per set on 123-bus, but only {ag_pr_zs34} on the unseen 34-bus feeder with the 123-bus threshold.{conf37_explain_en}",
                 "APS đăng ký trước: phủ {ag_conf123_cov} nhưng mỗi tập có {ag_pd_size} nhãn, nên chỉ {ag_pd_single} "
                 "số ca có tập 1 nhãn. APS ngẫu nhiên: phủ {ag_pr_cov} với {ag_pr_size} nhãn mỗi tập trên 123-bus, "
                 "nhưng chỉ phủ {ag_pr_zs34} trên lưới 34-bus chưa thấy khi dùng ngưỡng của 123-bus.{conf37_explain_vi}"),
        "why": ("It shows how far the coverage target holds: on the feeder it was calibrated on, not on a new one.",
                "Cho thấy mục tiêu độ phủ giữ được tới đâu: đúng trên lưới đã hiệu chỉnh, không đúng trên lưới mới."),
    },
    "table-hif-fusion": {
        "title": ("Two-tier Edge HIF-Sensor → Graph FLISR", "Kiến trúc 2 tầng Edge HIF-Sensor → Graph FLISR"),
        "what": ("Paired ablation on identical OpenDSS events comparing 60 Hz phasor features alone against adding "
                 "two scalar outputs (p_hif, hif_alarm) from a frozen 504-byte int8 Edge HIF-Sensor at each switch, "
                 "across passive (PerNodeGBDT, ZoneTreeGNN) and active DER/looped grids (ActivePerNodeGBDT, ActiveGridGATv2).",
                 "So sánh đối chứng trên cùng tập sự cố OpenDSS giữa đặc trưng pha 60 Hz thuần với khi ghép thêm "
                 "2 đại lượng vô hướng (p_hif, hif_alarm) từ cảm biến hồ quang biên int8 504 byte đóng băng tại mỗi dao, "
                 "trên cả lưới thụ động (PerNodeGBDT, ZoneTreeGNN) và lưới chủ động có DER/vòng kín (ActivePerNodeGBDT, ActiveGridGATv2)."),
        "read": ("{hif_read_en}", "{hif_read_vi}"),
        "why": ("At 400 Ω on 4.16 kV, the 60 Hz fault current ({s2l_i400_123}) is buried in 1% CT noise. Detecting "
                "arc harmonics locally at 15.36 kHz and passing compact scores into the graph targets that ceiling directly.",
                "Ở 400 Ω trên lưới 4.16 kV, dòng sự cố 60 Hz ({s2l_i400_123}) chìm trong nhiễu CT 1%. Phát hiện sóng hài "
                "hồ quang cục bộ ở 15.36 kHz rồi đưa điểm số gọn vào đồ thị nhắm thẳng vào giới hạn vật lý đó."),
    },
    "table-hif-surfaces": {
        "title": ("Breakdown across 5 Emanuel arc surfaces", "Phân rã theo 5 bề mặt hồ quang Emanuel"),
        "what": ("Zone localization accuracy on arcing high-impedance ground faults split by the 5 simulated contact "
                 "surfaces (wet grass, wet sand, concrete, dry grass, dry asphalt) from the two-diode Emanuel arc model.",
                 "Độ chính xác định vị vùng trên các sự cố chạm đất trở kháng cao có hồ quang, tách theo 5 bề mặt tiếp "
                 "xúc mô phỏng (cỏ ướt, cát ướt, bê tông, cỏ khô, nhựa đường khô) của mô hình hồ quang hai diode Emanuel."),
        "read": ("{hif_surf_read_en}", "{hif_surf_read_vi}"),
        "why": ("Higher ignition voltage and resistance (dry grass, dry asphalt) produce sparser, weaker arcs and test "
                "whether the two-tier detector holds beyond easy wet-ground cases. All 5 surfaces are simulated.",
                "Điện áp đánh lửa và điện trở cao hơn (cỏ khô, nhựa đường khô) tạo hồ quang thưa và yếu hơn, kiểm tra xem "
                "hệ 2 tầng có giữ vững ngoài các ca đất ướt dễ hay không. Cả 5 bề mặt đều là mô phỏng."),
    },
    "table-hif-disturbances": {
        "title": ("False-alarm rate on 7 background disturbances", "Tỉ lệ báo động giả trên 7 nhiễu nền"),
        "what": ("Share of active-grid NO_FAULT events wrongly flagged as a fault, broken down across 7 simulated "
                 "time-domain disturbances including hard negatives (arc welder, transformer inrush, nonlinear loads).",
                 "Tỉ lệ các sự kiện không sự cố (NO_FAULT) trên lưới chủ động bị báo nhầm là sự cố, tách theo 7 dạng nhiễu "
                 "nền miền thời gian mô phỏng gồm cả âm tính khó (máy hàn hồ quang, dòng xung kích MBA, tải phi tuyến)."),
        "read": ("{hif_dist_read_en}", "{hif_dist_read_vi}"),
        "why": ("Adding an edge arc score is only useful if harmonic-rich normal loads (welders, inrush, inverters) "
                "do not flood Graph FLISR with nuisance trips.",
                "Thêm điểm hồ quang từ cảm biến biên chỉ có ích khi các tải bình thường giàu sóng hài (máy hàn, dòng xung "
                "kích, nghịch lưu) không làm Graph FLISR cắt nhầm hàng loạt."),
    },
    "table-hif-realistic": {
        "title": ("Branch-10 Before/After: realistic arcing + CT/PT noise", "Đối chứng Trước/Sau Nhánh 10: hồ quang chập chờn + nhiễu CT/PT"),
        "what": ("Three-stage comparison on simulated feeders: legacy clean 60 Hz → Branch-10 realistic 60 Hz "
                 "(intermittent Emanuel R_eff, per-zone load drift, CT/PT bias + 0.5 A floor, where ml_full SLG 400 Ω "
                 "drops to {r400}) → paired Realistic + Edge 15.36 kHz (frozen 504 B int8 Tier-1 MLP) for ml_full, "
                 "PerNodeGBDT, ZoneTreeGNN, and unseen 34-bus / active branches where run.",
                 "Bảng đối chứng 3 cột trên mô phỏng: 60 Hz sạch cũ → 60 Hz thực tế Nhánh 10 (hồ quang chập chờn Emanuel "
                 "R_eff, trôi tải theo vùng, sai số CT/PT + sàn 0.5 A khiến ml_full SLG 400 Ω tụt xuống {r400}) → ghép "
                 "Thực tế + Edge 15.36 kHz (Tiny MLP int8 504 B đóng băng) cho ml_full, PerNodeGBDT, ZoneTreeGNN và nhánh "
                 "34-bus / lưới chủ động đã chạy thật."),
        "read": ("{hif_real_read_en}", "{hif_real_read_vi}"),
        "why": ("Tests whether the two-tier architecture still rescues high-impedance faults when Tier 1 receives "
                "genuinely attenuated r_eff fault current and intermittent arc extinction cycles, without cheating on "
                "clean linear currents (OpenDSS + Emanuel arc simulation).",
                "Kiểm tra xem kiến trúc 2 tầng có còn cứu được sự cố trở kháng cao khi Tầng 1 cũng phải chịu dòng suy "
                "giảm thực theo r_eff và các chu kỳ tắt/mồi chập chờn (không ăn gian bằng dòng tuyến tính sạch; mô phỏng OpenDSS + hồ quang Emanuel)."),
    },
    "table-hif-realistic-arc": {
        "title": ("Intermittent vs. continuous arcs & 5 Emanuel surfaces (Branch 10)", "Hồ quang chập chờn vs. liên tục & 5 bề mặt Emanuel (Nhánh 10)"),
        "what": ("Breakdown of Branch-10 realistic arcing ground faults (IEEE 123-bus) by conduction regime "
                 "(intermittent arc_duty < 1.0 vs. continuous arc_duty == 1.0) and across all 5 simulated Emanuel "
                 "surfaces (wet grass, wet sand, concrete, dry grass, dry asphalt).",
                 "Phân rã sự cố chạm đất hồ quang thực tế Nhánh 10 (IEEE 123-bus) theo chế độ dẫn (chập chờn "
                 "arc_duty < 1.0 so với liên tục arc_duty == 1.0) và trên đủ 5 bề mặt Emanuel mô phỏng (cỏ ướt, cát ướt, "
                 "bê tông, cỏ khô, nhựa đường khô)."),
        "read": ("{hif_real_arc_read_en}", "{hif_real_arc_read_vi}"),
        "why": ("Intermittent extinction cycles (15%–65% off) directly stress the Tier-1 PERSIST = 3 consecutive-window "
                "counter; reporting every surface shows whether hard dry surfaces still recover.",
                "Chu kỳ tắt/mồi chập chờn (tắt 15%–65% số chu kỳ) thử thách trực tiếp bộ đếm duy trì PERSIST = 3 liên "
                "tiếp của Tầng 1; báo cáo đủ 5 bề mặt cho thấy trung thực các bề mặt khô khó vẫn hồi phục tới đâu."),
    },
    "table-hif-realistic-miss": {
        "title": ("1 sensor offline under Branch-10 realistic noise (R4)", "Mất 1 cảm biến dưới nhiễu thực tế Nhánh 10 (R4)"),
        "what": ("Zone accuracy when any single switch loses both its 60 Hz phasor channels and its local Edge HIF "
                 "(p_hif, hif_alarm) outputs simultaneously (worst-case, mean across devices, and mean on SLG 200–400 Ω).",
                 "Độ chính xác định vị vùng khi bất kỳ một thiết bị đóng cắt nào mất đồng thời cả kênh đo 60 Hz lẫn "
                 "tín hiệu Edge HIF (p_hif, hif_alarm) tại chỗ (tệ nhất, trung bình mọi thiết bị và trung bình trên "
                 "SLG 200–400 Ω)."),
        "read": ("{hif_real_miss_read_en}", "{hif_real_miss_read_vi}"),
        "why": ("Because the edge sensor shares the same IED enclosure as the 60 Hz CT/PT, an outage blanks both at once; "
                "R4 verifies that adding Edge features never makes single-sensor outages worse.",
                "Vì cảm biến biên nằm cùng tủ IED với mạch đo 60 Hz, khi mất kết nối cả hai cùng mất; tiêu chí R4 kiểm "
                "chứng rằng ghép Edge không làm hệ thống yếu đi khi mất 1 cảm biến."),
    },
    "evidence": {
        "title": ("Verification, provenance & scientific checks", "Chứng thực, kiểm chứng & độ tin cậy khoa học"),
        "what": ("A reviewer-ready audit panel read directly from all {prov_manifests} SHA-256 manifests in "
                 "results/provenance/ ({prov_files} result files), pairing cryptographic hashes with the failures, "
                 "simulation limits, and static-page security commitments.",
                 "Khối kiểm toán dành cho giảng viên và phản biện, đọc trực tiếp từ toàn bộ {prov_manifests} manifest "
                 "SHA-256 trong results/provenance/ ({prov_files} file kết quả), đặt mã băm mật mã ngay cạnh các ca "
                 "thất bại trung thực, giới hạn mô phỏng và cam kết bảo mật trang tĩnh."),
        "read": ("Green ✓ means 100% hash match ({prov_changed} changed, {prov_missing} missing, {prov_unrec} unrecorded). "
                 "Red ✕ and amber ! chips highlight failures and physical limits right beside passing evidence.",
                 "Nhãn ✓ xanh nghĩa là khớp băm 100% ({prov_changed} sửa đổi, {prov_missing} thiếu, {prov_unrec} chưa ghi). "
                 "Nhãn ✕ đỏ và ! vàng nêu rõ các ca thất bại trung thực và giới hạn vật lý ngay cạnh bằng chứng đạt."),
        "why": ("Any lecturer or reviewer can verify every figure locally in two commands without trusting screenshots.",
                "Mọi giảng viên hay phản biện đều có thể tự kiểm chứng toàn bộ số liệu trên máy bằng 2 lệnh mà không cần tin vào ảnh chụp."),
    },
    "table-provenance": {
        "title": ("SHA-256 Provenance Ledger", "Sổ cái chứng thực SHA-256"),
        "what": ("All {prov_manifests} manifests in results/provenance/*.json with producer ID, Local/Kaggle run source, "
                 "event count, shortened SHA-256 with one-click copy, and live verification status.",
                 "Toàn bộ {prov_manifests} manifest trong results/provenance/*.json gồm mã thí nghiệm, nguồn chạy Local/Kaggle, "
                 "số sự kiện, SHA-256 rút gọn kèm nút sao chép và trạng thái khớp trực tiếp."),
        "read": ("Click Copy to copy the full 64-character SHA-256, or expand the full {prov_files}-file manifest below "
                 "to download and verify any JSON or CSV directly.",
                 "Bấm Sao chép để lấy đủ 64 ký tự SHA-256, hoặc mở danh sách đủ {prov_files} file bên dưới để tải và "
                 "đối chiếu trực tiếp từng file JSON/CSV."),
        "why": ("Proves every result file matches the script run that produced it and was never edited by hand.",
                "Chứng minh mọi file kết quả đều khớp với lần chạy sinh ra nó và không bị chỉnh sửa thủ công."),
    },
    "table-honesty": {
        "title": ("Passed evidence vs. honest failures & limits", "Bằng chứng đạt vs. ca thất bại trung thực & giới hạn"),
        "what": ("Side-by-side summary of passing criteria (Main FLISR, 10/11 unseen multi-feeder, H1–H4 HIF-Fusion) "
                 "next to honest failures (IEEE 37-bus ungrounded delta SLG P1-Fail, BusGraphGNN vs Takagi, cross-feeder "
                 "conformal coverage) and the VeHIF real-arc domain gap.",
                 "Bảng đối chiếu song song giữa bằng chứng đạt tiêu chí (FLISR chính, 10/11 đa lưới, H1–H4 HIF-Fusion) "
                 "với các ca thất bại trung thực (P1-Fail SLG lưới cáp ngầm delta IEEE 37-bus, BusGraphGNN thua Takagi, "
                 "conformal liên lưới) và khoảng cách miền hồ quang thật VeHIF."),
        "read": ("Every project metric comes directly from results/ (OpenDSS/LTspice simulations and offline public datasets); the VeHIF domain-gap check is "
                 "cited explicitly from research/hif-fusion/PLAN.md.",
                 "Mọi chỉ số của dự án đều đọc trực tiếp từ results/ (mô phỏng OpenDSS/LTspice và bộ dữ liệu công khai ngoại tuyến); đối chiếu khoảng cách miền "
                 "VeHIF được trích nguồn rõ từ research/hif-fusion/PLAN.md."),
        "why": ("Reporting where a model breaks under real physics builds scientific trust far more than hiding failures.",
                "Báo cáo trung thực nơi mô hình gãy vì giới hạn vật lý tạo độ tin cậy khoa học hơn nhiều so với việc giấu lỗi."),
    },
    "table-comtrade": {
        "needs_ct": True,
        "title": ("COMTRADE ingest & parity check", "Kiểm chứng đọc COMTRADE & khớp đặc trưng"),
        "what": ("Verification of the IEEE C37.111 COMTRADE reader and feature converter across {ct_pub} public "
                 "open-source relay samples and {ct_sim} simulated round-trips (OpenDSS, LTspice, synthetic HIF).",
                 "Kết quả kiểm thử bộ đọc và đổi đặc trưng COMTRADE (IEEE C37.111) trên {ct_pub} file mẫu công khai "
                 "và {ct_sim} bản ghi sóng mô phỏng vòng kín (OpenDSS, LTspice, hồ quang HIF mô phỏng)."),
        "read": ("{ct_passed}/{ct_total} checks passed; on 10-device OpenDSS round-trips, {ct_dss_match}/{ct_dss_total} "
                 "zone predictions match direct simulation (max relative feature error {ct_dss_rel}). A single device "
                 "fills only {ct_single_feat}/{ct_all_feat} Tier-2 features.",
                 "Đạt {ct_passed}/{ct_total} ca kiểm thử; trên bộ OpenDSS đủ 10 thiết bị, {ct_dss_match}/{ct_dss_total} "
                 "dự đoán vùng khớp hoàn toàn với mô phỏng trực tiếp (sai số tương đối lớn nhất {ct_dss_rel}). Một "
                 "thiết bị đơn lẻ chỉ điền {ct_single_feat}/{ct_all_feat} đặc trưng Tier-2."),
        "why": ("Proves the waveform-to-feature bridge matches the exact schema the models expect, so real utility "
                "COMTRADE files can be fed directly once available.",
                "Chứng minh cầu nối từ dạng sóng sang đặc trưng khớp đúng khuôn của mô hình, để khi xin được file "
                "COMTRADE thật từ điện lực chỉ cần đưa thẳng vào lệnh."),
    },
}

# What the guide says about the parts of the 3D feeder model. Filled per object by
# shf/dashboard.py (model_texts); {name} fields come from the results and the geometry.
MODEL = {
    "zone": {
        "title": ("Zone {zone}", "Zone {zone}"),
        "what": ("{kw} kW across {loads} loads and {kft} kft of line, fed through {device}. Upstream: {parent}.",
                 "{kw} kW gồm {loads} điểm tải và {kft} kft đường dây, được cấp qua {device_vi}. Phía trên: "
                 "{parent_vi}."),
        "read": ("The model finds faults in this zone {recall} of the time and wrongly blames it for {fpr} of "
                 "faults elsewhere.",
                 "Mô hình tìm đúng sự cố ở vùng này {recall} số lần, và đổ nhầm cho vùng này {fpr} số sự cố ở nơi "
                 "khác."),
        "why": ("If a fault hits here: {restore}", "Nếu sự cố xảy ra ở đây: {restore_vi}"),
    },
    "recloser": {
        "title": ("{name} · feeder-head recloser", "{name} · recloser đầu tuyến"),
        "what": ("The breaker at the start of the feeder. It trips on a fault, recloses a few times, and locks out if "
                 "the fault is still there.",
                 "Máy cắt ở đầu tuyến. Nó cắt khi có sự cố, tự đóng lại vài lần, và mở hẳn (lockout) nếu sự cố vẫn "
                 "còn."),
        "read": ("Every fault in this study starts with {name} locking out the whole feeder.",
                 "Mọi sự cố trong nghiên cứu đều bắt đầu bằng việc {name} cắt hẳn toàn tuyến."),
        "why": ("That lockout is what starts fault location, isolation and restoration.",
                "Lần cắt hẳn đó chính là thứ khởi động việc định vị, cô lập và khôi phục."),
    },
    "ieee": {
        "title": ("{name} · sectionalizing switch", "{name} · dao phân đoạn"),
        "what": ("A switch from the IEEE test case that splits the feeder; it feeds zone {zone}.",
                 "Dao có sẵn trong lưới thử nghiệm IEEE, chia tuyến thành nhiều đoạn; nó cấp điện cho vùng {zone}."),
        "read": ("Its current and voltage readings are part of what the fault-location model sees.",
                 "Số đo dòng và áp của nó là một phần dữ liệu mà mô hình định vị sự cố nhìn vào."),
        "why": ("Opening it cuts zone {zone} off from everything upstream.",
                "Mở dao này là tách vùng {zone} khỏi toàn bộ phần phía trên."),
    },
    "added": {
        "title": ("{name} · automated switch (added)", "{name} · dao tự động (thêm vào)"),
        "what": ("An automated switch added in this study on an existing line, so the feeder splits into smaller "
                 "zones. It feeds zone {zone}.",
                 "Dao tự động được thêm vào trong nghiên cứu này trên một đoạn dây có sẵn, để chia tuyến thành các vùng "
                 "nhỏ hơn. Nó cấp điện cho vùng {zone}."),
        "read": ("It reports current and voltage just like the IEEE switches.",
                 "Nó gửi số đo dòng và áp giống như các dao của IEEE."),
        "why": ("Smaller zones mean fewer customers out and a shorter patrol after a fault.",
                "Vùng càng nhỏ thì sau sự cố càng ít khách hàng mất điện và quãng tuần tra càng ngắn."),
    },
    "tie": {
        "title": ("{name} · tie switch (normally open)", "{name} · dao liên lạc (thường mở)"),
        "what": ("{what}", "{what_vi}"),
        "read": ("{read}", "{read_vi}"),
        "why": ("Ties are how healthy zones beyond a fault get power back before the repair.",
                "Dao liên lạc là cách để các vùng lành phía sau chỗ sự cố có điện lại trước khi sửa xong."),
    },
    "reg": {
        "title": ("{name} · voltage regulator", "{name} · bộ điều áp"),
        "what": ("Raises or lowers voltage in small steps to keep customers within limits. It sits at bus {bus}; the "
                 "substation has Reg 1.",
                 "Tăng hoặc giảm điện áp theo từng nấc nhỏ để giữ điện áp khách hàng trong giới hạn. Nó đặt ở bus "
                 "{bus}; trạm nguồn có Reg 1."),
        "read": ("During a fault study its taps are frozen, so the measurements reflect the fault, not the regulator.",
                 "Khi mô phỏng sự cố, nấc điều áp được giữ cố định, nên số đo phản ánh sự cố chứ không phải bộ điều áp."),
        "why": ("Long feeders lose voltage along the way; regulators keep it within 0.95–1.05 pu.",
                "Tuyến dài bị sụt áp dọc đường; bộ điều áp giữ điện áp trong khoảng 0.95–1.05 pu."),
    },
    "cap": {
        "title": ("{name} · capacitor bank", "{name} · tụ bù"),
        "what": ("{kvar} kvar of reactive power at bus {bus}.", "{kvar} kvar công suất phản kháng ở bus {bus}."),
        "read": ("It supplies reactive power locally, so less current has to flow from the substation.",
                 "Tụ cấp công suất phản kháng tại chỗ, nên dòng điện từ trạm phải tải ít hơn."),
        "why": ("That props up voltage and cuts losses, most of all at the end of long branches.",
                "Nhờ vậy điện áp được nâng lên và tổn thất giảm, nhất là ở cuối các nhánh dài."),
    },
    "source": {
        "title": ("Substation · bus {bus}", "Trạm nguồn · bus {bus}"),
        "what": ("The 4.16 kV source that feeds the whole test feeder, with voltage regulator Reg 1.",
                 "Nguồn 4.16 kV cấp điện cho toàn bộ lưới thử nghiệm, kèm bộ điều áp Reg 1."),
        "read": ("Power flows outward from here through recloser Sw1.",
                 "Điện đi từ đây ra ngoài qua recloser Sw1."),
        "why": ("“Upstream” on this page always means closer to the substation.",
                "“Phía trên” trên trang này luôn có nghĩa là gần trạm nguồn hơn."),
    },
    "load": {
        "title": ("Bus {bus} · load", "Bus {bus} · phụ tải"),
        "what": ("{kw} kW of customer load at bus {bus}, in zone {zone}.",
                 "{kw} kW phụ tải khách hàng ở bus {bus}, thuộc vùng {zone}."),
        "read": ("Column height is load size: the tallest columns are the biggest customers.",
                 "Chiều cao cột là độ lớn phụ tải: cột cao nhất là khách hàng lớn nhất."),
        "why": ("Loads are what restoration is trying to bring back; every kW restored early counts.",
                "Phụ tải là thứ mà việc khôi phục muốn cấp điện lại; mỗi kW có điện sớm đều có giá trị."),
    },
}

TIE_TEXT = {  # what / read for each tie, (English, Vietnamese)
    "Sw7": (("A normally open link between two branches of this feeder (bus 151 to bus 300).",
             "Mối nối thường mở giữa hai nhánh của chính tuyến này (bus 151 tới bus 300)."),
            ("Restoration closes it only after a power flow confirms voltage, current and radial limits.",
             "Việc khôi phục chỉ đóng nó sau khi tính trào lưu xác nhận điện áp, dòng điện và hình tia đều đạt.")),
    "Sw8": (("A single-phase tie from the IEEE test case (bus 54 to bus 94).",
             "Dao liên lạc một pha có sẵn trong lưới IEEE (bus 54 tới bus 94)."),
            ("It stays open in every case: one phase cannot pick up three-phase load.",
             "Nó luôn mở trong mọi trường hợp: một pha không thể nhận tải ba pha.")),
    "Sw9": (("A normally open link from bus 450 to an adjacent feeder, modeled as a 4.16 kV source.",
             "Mối nối thường mở từ bus 450 sang tuyến kế bên, mô phỏng như một nguồn 4.16 kV."),
            ("Restoration closes it only after a power flow confirms voltage, current and radial limits.",
             "Việc khôi phục chỉ đóng nó sau khi tính trào lưu xác nhận điện áp, dòng điện và hình tia đều đạt.")),
}


# How-to-read guides shown above charts and tables in the report (see read_guide() and xbox() in
# shf/dashboard.py). key: (kind, English bullets, Vietnamese bullets). The guides say how to read a
# chart or table; they carry no result numbers, which stay in the charts and tables (AGENTS rule 8).
READ = {
    # 2 · fault location
    "chart-res": ("chart", [
        "<b>Across:</b> fault resistance in ohms. Left is a solid short circuit; right is a weak fault through a high resistance, such as a line lying on dry ground.",
        "<b>Up:</b> the share of faults put in the right zone. Higher is better.",
        "<b>Each line is one method</b> (colours in the key just above the chart). Where a line falls is where that method starts to miss weak faults. Point at a dot to see its value.",
    ], [
        "<b>Trục ngang:</b> điện trở sự cố (Ω). Bên trái là chạm chập trực tiếp; bên phải là sự cố yếu qua điện trở lớn, ví dụ dây rơi trên nền khô.",
        "<b>Trục dọc:</b> tỉ lệ sự cố được xếp đúng vùng. Càng cao càng tốt.",
        "<b>Mỗi đường là một phương pháp</b> (màu theo chú thích ngay trên biểu đồ). Chỗ đường đi xuống là nơi phương pháp bắt đầu bỏ sót sự cố yếu. Rê chuột hoặc chạm vào một chấm để xem số.",
    ]),
    "table-type": ("table", [
        "<b>Each row is one method;</b> each column one kind of fault: 3PH = all three phases shorted, LL = two phases, LLG = two phases to ground, SLG = one phase to ground.",
        "<b>Each cell</b> is the share of that kind of fault put in the right zone. Higher is better.",
        "<b>Read down a column</b> to see which method handles that fault best. SLG deserves the closest look, because a ground fault can draw very little current.",
    ], [
        "<b>Mỗi hàng là một phương pháp;</b> mỗi cột là một loại sự cố: 3PH = chạm cả ba pha, LL = chạm hai pha, LLG = hai pha chạm đất, SLG = một pha chạm đất.",
        "<b>Mỗi ô</b> là tỉ lệ sự cố loại đó được xếp đúng vùng. Càng cao càng tốt.",
        "<b>Đọc dọc theo một cột</b> để xem phương pháp nào xử lý loại sự cố đó tốt nhất. Nên xem kỹ cột SLG, vì sự cố chạm đất có thể kéo dòng rất nhỏ.",
    ]),
    "chart-sensor": ("chart", [
        "<b>Each bar</b> is the accuracy when the named switch stops sending data and the model works with the other nine.",
        "<b>The dashed vertical line</b> is the accuracy with every sensor online. The further a bar falls short of it, the more that switch matters.",
        "<b>Bars are sorted:</b> the switch whose loss hurts most is at the top.",
    ], [
        "<b>Mỗi thanh</b> là độ chính xác khi dao có tên đó ngừng gửi số liệu và mô hình chỉ dùng chín dao còn lại.",
        "<b>Vạch dọc nét đứt</b> là độ chính xác khi đủ mọi cảm biến. Thanh càng ngắn hơn vạch thì dao đó càng quan trọng.",
        "<b>Các thanh đã được sắp xếp:</b> dao mà khi mất gây hại nhiều nhất nằm trên cùng.",
    ]),
    # 2b · LTspice
    "chart-dc": ("chart", [
        "<b>Across:</b> time in milliseconds; the fault starts partway along. <b>Up:</b> fault current in kA.",
        "<b>Solid curve:</b> the fault starts at the worst moment, so a DC offset pushes the wave to one side. <b>Dashed curve:</b> the same fault started with no offset.",
        "<b>Why it matters:</b> the offset makes the first peaks larger, so the CT and the relay must handle more than the steady current.",
    ], [
        "<b>Trục ngang:</b> thời gian (ms); sự cố bắt đầu ở giữa khung. <b>Trục dọc:</b> dòng sự cố (kA).",
        "<b>Đường liền:</b> sự cố bắt đầu ở thời điểm xấu nhất nên thành phần DC đẩy sóng lệch về một phía. <b>Đường nét đứt:</b> cùng sự cố nhưng không có DC lệch.",
        "<b>Vì sao quan trọng:</b> DC lệch làm các đỉnh đầu lớn hơn, nên biến dòng và rơ-le phải chịu dòng lớn hơn dòng ổn định.",
    ]),
    "chart-arc": ("chart", [
        "<b>Across:</b> time in milliseconds, two cycles. <b>Up:</b> fault current in amperes.",
        "<b>Solid curve:</b> an arcing fault, which only conducts above a voltage threshold, so the wave is flattened and distorted. <b>Dashed curve:</b> a plain resistor drawing the same RMS current, a clean sine.",
        "<b>Why it matters:</b> both curves have the same RMS value, so a meter that reads only RMS sees no difference. The distortion is what the edge sensor looks for.",
    ], [
        "<b>Trục ngang:</b> thời gian (ms), hai chu kỳ. <b>Trục dọc:</b> dòng sự cố (A).",
        "<b>Đường liền:</b> sự cố có hồ quang, chỉ dẫn điện khi điện áp vượt ngưỡng nên sóng bị bẹt và méo. <b>Đường nét đứt:</b> điện trở thường có cùng dòng hiệu dụng, sóng sin sạch.",
        "<b>Vì sao quan trọng:</b> hai đường có cùng giá trị hiệu dụng, nên đồng hồ chỉ đo hiệu dụng không thấy khác biệt. Chính độ méo là thứ cảm biến biên tìm.",
    ]),
    # 2c · other feeders, active grid, bus ranking, conformal
    "chart-transfer": ("chart", [
        "<b>Each bar is one test feeder</b> the model never trained on. Its length is the accuracy of the better of the two models (GBDT or graph network), with no retraining.",
        "<b>The dashed vertical line</b> is the pass bar set before the run. A bar that reaches it passes.",
        "Point at a bar to see GBDT, the graph network and the FPI baseline separately.",
    ], [
        "<b>Mỗi thanh là một lưới thử nghiệm</b> mà mô hình chưa từng học. Độ dài là độ chính xác của mô hình tốt hơn trong hai mô hình (GBDT hoặc mạng đồ thị), không học lại.",
        "<b>Vạch dọc nét đứt</b> là ngưỡng đạt đặt trước khi chạy. Thanh chạm tới vạch là đạt.",
        "Rê chuột hoặc chạm vào thanh để xem riêng GBDT, mạng đồ thị và đối chứng FPI.",
    ]),
    "chart-active-grid": ("chart", [
        "<b>Each row is one test</b> (a feeder and a setting). The grey bar is the per-node GBDT; the coloured bar is ActiveGridGATv2.",
        "<b>Accuracy rows:</b> the longer bar wins. <b>The row marked ↓</b> counts false alarms on events that are not faults: there the shorter bar wins.",
        "Compare the two bars in a row to see which model does better in that setting.",
    ], [
        "<b>Mỗi hàng là một phép thử</b> (một lưới và một chế độ). Thanh xám là GBDT theo nút; thanh màu là ActiveGridGATv2.",
        "<b>Các hàng độ chính xác:</b> thanh dài hơn thắng. <b>Hàng có dấu ↓</b> đếm báo nhầm trên sự kiện không phải sự cố: ở hàng đó thanh ngắn hơn mới thắng.",
        "So hai thanh trong cùng một hàng để biết mô hình nào tốt hơn trong chế độ đó.",
    ]),
    "chart-ieee37": ("chart", [
        "<b>Each row is one way of testing IEEE 37-bus.</b> Grey = per-node GBDT; orange = graph network.",
        "<b>The dashed vertical line</b> is the pass bar. Compare the phase-fault row with the ground-fault (SLG) row: the gap shows why this feeder fails without retraining.",
        "<b>The in-domain and few-shot rows</b> show what happens once the model sees data from this feeder.",
    ], [
        "<b>Mỗi hàng là một cách thử trên IEEE 37 nút.</b> Xám = GBDT theo nút; cam = mạng đồ thị.",
        "<b>Vạch dọc nét đứt</b> là ngưỡng đạt. So hàng sự cố pha với hàng chạm đất (SLG): khoảng cách giữa hai hàng cho thấy vì sao lưới này không đạt khi chưa học lại.",
        "<b>Hàng học tại chỗ và tinh chỉnh ít mẫu</b> cho thấy kết quả khi mô hình đã thấy dữ liệu của chính lưới này.",
    ]),
    "table-bus-stage": ("table", [
        "<b>After the zone is chosen,</b> this step ranks the buses inside it. Each row is one ranking method.",
        "<b>Top-1</b> = the first guess is the faulted bus; <b>top-3</b> = the faulted bus is among the first three guesses. Higher is better.",
        "<b>Compare each method with the random row</b> to see how much it adds over guessing.",
    ], [
        "<b>Sau khi đã chọn vùng,</b> bước này xếp hạng các bus bên trong vùng. Mỗi hàng là một cách xếp hạng.",
        "<b>Top-1</b> = lần đoán đầu tiên trúng bus sự cố; <b>top-3</b> = bus sự cố nằm trong ba lần đoán đầu. Càng cao càng tốt.",
        "<b>So mỗi cách với hàng chọn ngẫu nhiên</b> để biết nó giỏi hơn đoán mò bao nhiêu.",
    ]),
    "chart-bus-stage": ("chart", [
        "<b>Each bar</b> is one method on one feeder: the share of faults whose true bus is among the method's three best guesses inside the chosen zone.",
        "<b>Longer is better.</b> The random bar is the baseline to beat.",
    ], [
        "<b>Mỗi thanh</b> là một cách xếp hạng trên một lưới: tỉ lệ sự cố có bus đúng nằm trong ba lần đoán đầu bên trong vùng đã chọn.",
        "<b>Càng dài càng tốt.</b> Thanh chọn ngẫu nhiên là mốc để so.",
    ]),
    "chart-conformal": ("chart", [
        "<b>Each bar</b> is how often the model's set of possible zones contains the true zone (its coverage), for one model, scoring rule and feeder.",
        "<b>The dashed vertical line is the target.</b> A bar that reaches it keeps the promise; a bar short of it means the sets are too small on that feeder.",
        "Point at a bar to see how many zones a set holds on average: smaller sets are more useful to a dispatcher.",
    ], [
        "<b>Mỗi thanh</b> là tần suất tập các vùng có thể của mô hình chứa vùng đúng (độ phủ), cho một mô hình, một cách tính điểm và một lưới.",
        "<b>Vạch dọc nét đứt là mục tiêu.</b> Thanh chạm vạch là giữ đúng cam kết; thanh ngắn hơn nghĩa là tập quá nhỏ trên lưới đó.",
        "Rê chuột hoặc chạm vào thanh để xem trung bình một tập có mấy vùng: tập càng nhỏ càng có ích cho điều độ viên.",
    ]),
    "table-mfb": ("table", [
        "<b>Each row is one test feeder</b> from the official OpenDSS circuits; the first rows are the training feeder and the reference feeders.",
        "<b>FPI, zero-shot GBDT and zero-shot GNN</b> are zone accuracies with no retraining; higher is better. <b>1 sensor off</b> repeats the test with one switch silent.",
        "<b>Verdict</b> applies the pass rule set before the run. Rows with dashes were not evaluated, and the last column says why.",
    ], [
        "<b>Mỗi hàng là một lưới thử nghiệm</b> trong bộ mạch OpenDSS chính thức; các hàng đầu là lưới dùng để học và các lưới tham chiếu.",
        "<b>FPI, GBDT 0-shot và GNN 0-shot</b> là độ chính xác vùng khi không học lại; càng cao càng tốt. <b>Mất 1 cảm biến</b> lặp lại phép thử khi một dao im lặng.",
        "<b>Kết luận</b> áp dụng quy tắc đạt đặt trước khi chạy. Hàng có dấu gạch là lưới không được đánh giá, và cột cuối ghi lý do.",
    ]),
    # 2d · two tiers together
    "chart-hif-clean": ("chart", [
        "<b>Each row is one model on one grid.</b> Grey = 60 Hz measurements only; green = the same model also given the edge sensor's two values.",
        "<b>Accuracy rows:</b> a green bar longer than the grey one means the sensor helped. <b>The row marked ↓</b> is false alarms: there the shorter bar is better.",
        "These arcs are simulated, so read the gain as an upper bound.",
    ], [
        "<b>Mỗi hàng là một mô hình trên một lưới.</b> Xám = chỉ dùng số đo 60 Hz; xanh lá = cùng mô hình đó có thêm hai giá trị từ cảm biến biên.",
        "<b>Các hàng độ chính xác:</b> thanh xanh dài hơn thanh xám nghĩa là cảm biến có giúp. <b>Hàng có dấu ↓</b> là báo nhầm: ở hàng đó thanh ngắn hơn mới tốt.",
        "Hồ quang ở đây là mô phỏng, nên hãy đọc mức tăng như một mức trần.",
    ]),
    "table-hif-surfaces": ("table", [
        "<b>Each row is one simulated ground surface</b> for the arc (wet grass, sand, concrete and so on); the second column gives the arc model's settings for it.",
        "<b>Each cell</b> reads 'before → after': accuracy with 60 Hz only, then with the edge sensor added; the better value is in bold and the change is in brackets.",
    ], [
        "<b>Mỗi hàng là một loại bề mặt mô phỏng</b> nơi hồ quang xảy ra (cỏ ướt, cát, bê tông…); cột thứ hai ghi thông số mô hình hồ quang cho bề mặt đó.",
        "<b>Mỗi ô</b> đọc là \"trước → sau\": độ chính xác khi chỉ dùng 60 Hz, rồi khi thêm cảm biến biên; số tốt hơn được in đậm, mức thay đổi nằm trong ngoặc.",
    ]),
    "table-hif-disturbances": ("table", [
        "<b>Each row is one kind of normal event that is not a fault</b> (a load step, a capacitor switching, a motor start…).",
        "<b>Each cell</b> is the false-alarm rate 'before → after' adding the edge sensor. <b>Lower is better;</b> the better value is in bold.",
    ], [
        "<b>Mỗi hàng là một loại sự kiện bình thường, không phải sự cố</b> (tải tăng đột ngột, đóng cắt tụ, khởi động động cơ…).",
        "<b>Mỗi ô</b> là tỉ lệ báo nhầm \"trước → sau\" khi thêm cảm biến biên. <b>Càng thấp càng tốt;</b> số tốt hơn được in đậm.",
    ]),
    "chart-hif-realistic": ("chart", [
        "<b>Each row is one model on one grid</b>, scored on weak ground faults (400 Ω, or 1–10 kΩ on the 34-bus feeder).",
        "<b>Grey</b> = realistic 60 Hz measurements only; <b>orange</b> = with the edge sensor's two values. The gap between the two bars in a row is the gain from the sensor. Longer is better.",
    ], [
        "<b>Mỗi hàng là một mô hình trên một lưới</b>, chấm trên sự cố chạm đất yếu (400 Ω, hoặc 1–10 kΩ trên lưới 34 nút).",
        "<b>Xám</b> = chỉ dùng số đo 60 Hz thực tế; <b>cam</b> = có thêm hai giá trị từ cảm biến biên. Khoảng cách giữa hai thanh trong một hàng là phần cảm biến đóng góp. Càng dài càng tốt.",
    ]),
    "table-hif-realistic-arc": ("table", [
        "<b>Each row is one kind of arc</b>: how steady it is, or the ground surface it burns on.",
        "<b>Each cell</b> reads 'before → after' adding the edge sensor, for the model in that column. Higher is better; the better value is in bold.",
    ], [
        "<b>Mỗi hàng là một kiểu hồ quang</b>: mức độ ổn định, hoặc bề mặt nơi nó cháy.",
        "<b>Mỗi ô</b> đọc là \"trước → sau\" khi thêm cảm biến biên, cho mô hình ở cột đó. Càng cao càng tốt; số tốt hơn được in đậm.",
    ]),
    "table-hif-realistic-miss": ("table", [
        "<b>Each row is one model with one switch silent.</b> The columns give the mean over all faults, the worst single missing switch, and the weak ground faults.",
        "<b>Each cell</b> reads 'before → after' adding the edge sensor. Higher is better.",
    ], [
        "<b>Mỗi hàng là một mô hình khi một dao im lặng.</b> Các cột là trung bình mọi sự cố, trường hợp mất dao tệ nhất, và sự cố chạm đất yếu.",
        "<b>Mỗi ô</b> đọc là \"trước → sau\" khi thêm cảm biến biên. Càng cao càng tốt.",
    ]),
    "table-hif-realistic-dist": ("table", [
        "<b>Each row is one kind of normal event that is not a fault.</b> Each cell is the false-alarm rate 'before → after' adding the edge sensor.",
        "<b>Lower is better.</b> A rise after the arrow means the sensor made the model raise more false alarms on that event.",
    ], [
        "<b>Mỗi hàng là một loại sự kiện bình thường, không phải sự cố.</b> Mỗi ô là tỉ lệ báo nhầm \"trước → sau\" khi thêm cảm biến biên.",
        "<b>Càng thấp càng tốt.</b> Số tăng sau mũi tên nghĩa là cảm biến làm mô hình báo nhầm nhiều hơn với sự kiện đó.",
    ]),
    # 2e · COMTRADE
    "table-comtrade": ("table", [
        "<b>Each row is one group of test files</b> (public relay samples, or records exported from the simulation) that were read, turned into the model's inputs and checked.",
        "<b>Pass</b> counts the files that passed their group's check: a public sample must be read correctly; a file exported from the simulation must give back the same inputs and the same answer as the original. The last column holds the numbers behind the check.",
    ], [
        "<b>Mỗi hàng là một nhóm file thử</b> (mẫu rơ-le công khai, hoặc bản ghi xuất ra từ mô phỏng) đã được đọc, chuyển thành đầu vào của mô hình và kiểm tra.",
        "<b>Đạt</b> đếm số file qua được phép kiểm của nhóm: mẫu công khai phải được đọc đúng; file xuất từ mô phỏng phải cho lại đúng đầu vào và đúng câu trả lời như bản gốc. Cột cuối ghi các số đứng sau phép kiểm đó.",
    ]),
    # 3 · errors
    "table-zone": ("table", [
        "<b>One row per zone.</b> <b>Missed</b> = faults in this zone that the model put elsewhere; <b>wrongly blamed</b> = faults elsewhere that the model put here; <b>precision</b> = how often a 'this zone' answer is right.",
        "<b>Lower missed and wrongly-blamed rates and higher precision are better.</b> Compare the rows to see where the mistakes gather.",
    ], [
        "<b>Mỗi hàng là một vùng.</b> <b>Bỏ sót</b> = sự cố trong vùng này nhưng mô hình xếp sang vùng khác; <b>báo nhầm</b> = sự cố ở vùng khác nhưng mô hình xếp vào đây; <b>precision</b> = tỉ lệ câu trả lời \"vùng này\" là đúng.",
        "<b>Bỏ sót và báo nhầm càng thấp, precision càng cao thì càng tốt.</b> So các hàng để thấy lỗi tập trung ở đâu.",
    ]),
    "chart-dir": ("chart", [
        "<b>Only the wrong answers are counted here.</b> Each bar is how many errors point in that direction from the true zone: one zone up toward the substation (parent), one zone down (child), further away, a sibling zone, or another branch.",
        "<b>Longer bar = more errors of that kind.</b> Errors on the same path from the substation cost less, because the crew still walks the right line.",
    ], [
        "<b>Chỉ đếm các câu trả lời sai.</b> Mỗi thanh là số lỗi lệch theo một hướng so với vùng đúng: lên một vùng phía trạm (vùng cha), xuống một vùng (vùng con), lệch xa hơn, sang vùng anh em, hoặc sang nhánh khác.",
        "<b>Thanh càng dài thì lỗi kiểu đó càng nhiều.</b> Lỗi nằm trên cùng đường đi từ trạm ít tốn kém hơn, vì đội sửa chữa vẫn đi đúng tuyến dây.",
    ]),
    "table-defer": ("table", [
        "<b>Each row is one confidence cutoff.</b> Answers less sure than the cutoff go to a manual patrol instead of being trusted.",
        "<b>Read down the table:</b> a higher cutoff keeps fewer faults for the model, but the ones it keeps are answered more accurately. Pick the row whose trade-off is acceptable.",
    ], [
        "<b>Mỗi hàng là một ngưỡng độ tự tin.</b> Câu trả lời kém chắc chắn hơn ngưỡng sẽ chuyển sang tuần tra thủ công thay vì tin ngay.",
        "<b>Đọc từ trên xuống:</b> ngưỡng càng cao thì mô hình giữ lại càng ít sự cố, nhưng các sự cố được giữ lại đoán đúng hơn. Chọn hàng có mức đánh đổi chấp nhận được.",
    ]),
    # 4 · restoration
    "table-rest": ("table", [
        "<b>One row per faulted zone.</b> <b>Status</b> says whether the final switching plan keeps every limit; <b>ties closed</b> names the tie switches it uses.",
        "<b>kW back / dark:</b> healthy load brought back through ties, out of the healthy load left without power. <b>Still dark</b> lists zones that stay off until the repair.",
        "<b>Voltage</b> is the lowest and highest bus voltage after switching; <b>power flows checked</b> is how many candidate plans were tested.",
    ], [
        "<b>Mỗi hàng là một vùng bị sự cố.</b> <b>Trạng thái</b> cho biết phương án đóng cắt cuối cùng có giữ mọi giới hạn không; <b>tie đã đóng</b> ghi các dao liên lạc được dùng.",
        "<b>kW cấp lại / mất:</b> tải lành được cấp lại qua dao liên lạc, trên tổng tải lành bị mất điện. <b>Vẫn mất điện</b> ghi các vùng phải chờ sửa xong.",
        "<b>Điện áp</b> là điện áp thấp nhất và cao nhất trên các bus sau đóng cắt; <b>số lần tính trào lưu</b> là số phương án đã được thử.",
    ]),
    "chart-hour": ("chart", [
        "<b>Across:</b> the hour of the day when the fault happens, on a typical summer or winter day. <b>Up:</b> the share of the healthy cut-off load that tie switches bring back.",
        "<b>Each line is one season.</b> The dashed lines are the same plan when it must also hold until the repair ends, so they can only be equal or lower.",
        "<b>Where the lines dip,</b> the load is high and voltage limits leave less room to pick up customers. Point at a dot to see its value.",
    ], [
        "<b>Trục ngang:</b> giờ xảy ra sự cố trong một ngày hè hoặc ngày đông điển hình. <b>Trục dọc:</b> tỉ lệ tải lành bị cắt được dao liên lạc cấp lại.",
        "<b>Mỗi đường là một mùa.</b> Đường nét đứt là cùng phương án nhưng phải giữ được tới khi sửa xong, nên chỉ có thể bằng hoặc thấp hơn.",
        "<b>Chỗ đường đi xuống</b> là giờ tải cao, giới hạn điện áp còn ít chỗ để cấp lại cho khách hàng. Rê chuột hoặc chạm vào chấm để xem số.",
    ]),
    "heat-hour": ("chart", [
        "<b>Rows are the faulted zone, columns the hour of the day,</b> one block per season.",
        "<b>The colour of a cell</b> is the share of that zone's healthy cut-off load the ties bring back at that hour. Match it with the colour key just above the chart.",
        "<b>Read along a row</b> to see when a zone gains at night; a row that stays at the low end of the key gets little back at any hour.",
    ], [
        "<b>Hàng là vùng bị sự cố, cột là giờ trong ngày,</b> mỗi mùa một khối.",
        "<b>Màu của ô</b> là tỉ lệ tải lành bị cắt của vùng đó được dao liên lạc cấp lại vào giờ đó. So màu ô với thang màu ngay trên biểu đồ để đọc tỉ lệ.",
        "<b>Đọc dọc theo một hàng</b> để thấy vùng đó được lợi vào giờ nào; hàng suốt ngày ở mức thấp của thang màu là vùng hầu như không được cấp lại.",
    ]),
    # 5 · zones
    "table-zones": ("table", [
        "<b>One row per switching zone.</b> <b>Fed by</b> is the switch at its upstream edge; <b>upstream zone</b> is the zone that feeds it (the substation for the first one).",
        "<b>Load kW, load points and line kft</b> say how much load and line each zone holds; a long zone takes longer to patrol.",
    ], [
        "<b>Mỗi hàng là một vùng đóng cắt.</b> <b>Thiết bị cấp</b> là dao ở đầu vùng phía nguồn; <b>vùng phía trên</b> là vùng cấp điện cho nó (vùng đầu tiên được trạm cấp).",
        "<b>Tải kW, điểm tải và đường dây kft</b> cho biết mỗi vùng có bao nhiêu tải và bao nhiêu dây; vùng dài thì tuần tra lâu hơn.",
    ]),
    # evidence
    "table-provenance": ("table", [
        "<b>Each row is one recorded run</b> (an experiment): where it ran, what it covers, and its main result file.",
        "<b>Match</b> shows whether that file's SHA-256 fingerprint still equals the one recorded when it was written; any change to the file would break the match.",
    ], [
        "<b>Mỗi hàng là một lần chạy đã ghi lại</b> (một thí nghiệm): chạy ở đâu, phạm vi gì, và file kết quả chính của nó.",
        "<b>Khớp</b> cho biết dấu vân tay SHA-256 của file đó có còn trùng với dấu ghi lúc file được tạo không; file bị sửa dù chỉ một chút sẽ không còn khớp.",
    ]),
    "table-honesty": ("table", [
        "<b>Each row is one part of the study.</b> The third column lists what passed, with numbers from the result files; the fourth lists what failed or where the study stops.",
        "<b>Read both columns together:</b> a pass on the left is only as strong as the limits on the right.",
    ], [
        "<b>Mỗi hàng là một phần của nghiên cứu.</b> Cột thứ ba ghi phần đã đạt, kèm số từ file kết quả; cột thứ tư ghi phần thất bại hoặc chỗ nghiên cứu dừng lại.",
        "<b>Đọc hai cột cùng nhau:</b> một kết quả đạt ở bên trái chỉ chắc chắn trong phạm vi các giới hạn ở bên phải.",
    ]),
}
