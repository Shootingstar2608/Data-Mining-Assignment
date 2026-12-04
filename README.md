# Phân khúc khách hàng bằng Data Mining

Project lấy **Chương 3 của `main.pdf` làm chuẩn** cho cấu hình và số liệu.
Pipeline tái lập RFM scoring, K-Means, GMM k=4 và Ward; GMM độc lập từ PR #2
được giữ làm phân tích bổ sung.
Mục tiêu là mô tả hành vi khách hàng Online Retail và đề xuất các giả thuyết
chăm sóc/marketing. **K-Means k=4 là mô hình chính**; RFM scoring, GMM và Ward
là các phương án đối chiếu.

## Chạy từ đầu

Môi trường đã kiểm tra: **CPython 3.12**, Linux. Từ thư mục gốc repo:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python src/pipeline.py
```

Trên Windows, dùng `python -m venv .venv` và `.venv\Scripts\Activate.ps1`.
`requirements-lock.txt` khóa các phiên bản đã chạy; `requirements.txt` mô tả
khoảng phiên bản hỗ trợ nhưng môi trường khác vẫn cần kiểm tra lại.

Pipeline đọc `Online Retail.xlsx` một lần, làm sạch, tạo RFM/đặc trưng, chọn GMM
bằng BIC, kiểm tra độ nhạy regularization và seed, so sánh các mô hình trên cùng
ma trận, xuất biểu đồ và báo cáo, rồi xác minh model và kết quả đã lưu. Nếu một
bước lỗi, lệnh trả mã lỗi; chỉ đọc báo cáo mới sau khi có dòng `DONE`.
Không cần Jupyter để chạy pipeline. Thời gian chạy phụ thuộc máy.

## Kết quả hiện hành

- **[Báo cáo PDF](main.pdf)** — tài liệu chuẩn, ưu tiên phương pháp và bảng chi tiết ở Chương 3.
- **[Báo cáo tiếng Việt](docs/REPORT.md)** — số liệu được sinh từ bảng kết quả.
- `outputs/tables/customer_segments.csv` — đặc trưng, điểm baseline và nhãn từng mô hình.
- `outputs/tables/model_comparison.csv` — metrics toàn bộ khách trên cùng ma trận.
- `outputs/tables/segment_profiles.csv`, `segment_strategies.csv` — chân dung, hành động và KPI.
- `outputs/tables/kmeans_seed_stability.csv` — Bảng 10: k=3/4/5, 10 seed, so với seed 0.
- `outputs/tables/seed_stability.csv` — kiểm tra bổ sung mọi cặp seed cho K-Means/GMM k=4.
- `outputs/tables/gmm_selection.csv`, `outputs/figures/gmm_bic.png` — Hình 8, n_init=5, k=2–8.
- `outputs/figures/model_agreement.png` — ma trận ARI, Hình 10.
- `outputs/figures/rfm_vs_kmeans.png` — thành phần RFM, Hình 14.
- `outputs/tables/preprocessing_sensitivity.csv` — kiểm tra riêng tác động chặn 99%.
- `outputs/figures/` — phân phối, chọn k, PCA, chân dung và biểu đồ so sánh.
- `outputs/model/` — K-Means, GMM k=4 và scaler để kiểm tra lại phép gán nhóm.
- `outputs/gmm_bic/` — mô hình, probabilities, lựa chọn và độ nhạy GMM BIC.
- `outputs/data_audit.json`, `run_summary.json` — thống kê làm sạch, fingerprint và phiên bản.

Lần chạy theo PDF có 4.320 khách, K-Means 4 nhóm và GMM k=4 dùng 5 khởi tạo.
RFM scoring dùng `qcut(rank(method="first"), 5)` với CustomerID tăng dần.
Giá trị đồng hạng có thể nhận điểm khác nhau theo thứ tự dòng, đúng Mục 3.3.
Hình 8 khảo sát GMM full covariance k=2–8, không dùng BIC chọn mô hình so sánh.
Phân tích GMM BIC 8 nhóm trong `outputs/gmm_bic/` dùng cấu hình bổ sung riêng.
Xem phạm vi đối chiếu và các mâu thuẫn nội bộ PDF trong [PDF_ALIGNMENT.md](docs/PDF_ALIGNMENT.md).

## Cấu trúc repository

| Đường dẫn | Nội dung |
| --- | --- |
| `src/` | Pipeline, xử lý dữ liệu, mô hình và xác minh |
| `streamlit_app.py` | Demo tương tác |
| `data/`, `Online Retail.xlsx` | Dữ liệu đã xử lý và dữ liệu gốc |
| `outputs/` | Kết quả hiện hành đã tạo lại theo PDF, gồm model để chạy demo |
| `docs/`, `main.pdf` | Báo cáo, hướng dẫn demo và đối chiếu PDF |
| `notebooks/modeling.ipynb` | Notebook đọc kết quả hiện hành |
| `results/`, `notebooks/modeling_pr1_snapshot.ipynb` | Kết quả lịch sử và mốc kiểm thử PDF |
| `tests/`, `.github/workflows/` | Kiểm thử và CI tái lập từ Excel |

Môi trường `.venv/`, cache, file `.env` và cấu hình cá nhân được bỏ qua bởi Git.
Dữ liệu, model và hình trong `outputs/` được giữ trong repo để demo chạy ngay
sau khi clone; chạy pipeline khi cần tạo lại.

## Kiểm tra

```bash
python -m unittest discover -s tests -v
python src/verify_project.py
```

CI GitHub chạy kiểm tra hồi quy và toàn bộ pipeline từ Excel, rồi tải kết quả
thành artifact. CI chỉ bắt đầu sau khi nhánh được push lên GitHub.
Fingerprint CSV chuẩn hóa LF/CRLF để dùng nhất quán giữa Windows và Linux.
Model joblib chỉ nạp từ nguồn tin cậy và nên dùng cùng phiên bản thư viện đã lưu.

## Notebook

```bash
python -m pip install -r requirements-notebook.txt
jupyter lab notebooks/modeling.ipynb
```

Notebook hiện hành đọc kết quả của pipeline, không có bản huấn luyện riêng.
`notebooks/modeling_pr1_snapshot.ipynb` và `results/pr1_snapshot/` giữ nguyên
bản PR #1 dùng làm mốc đối chiếu với Chương 3 của PDF; pipeline fit lại model
và tests kiểm tra nhãn cùng metrics trùng mốc này. Các kết quả PR #2 trong
`results/gmm_*` và tài liệu tháng 10 là bản lịch sử; **không trộn với kết quả
`outputs/` hiện hành**.

## Quy ước phân tích

Đầu vào chính: `data/customer_features.csv`, chi tiêu ròng ghi nhận trong kỳ,
đã loại trùng và mã ngoài quy tắc sản phẩm. Ba mô hình cùng k=4 dùng chung
`StandardScaler(log1p(RFM))`, không chặn ngoại lệ. GMM BIC chọn số thành phần
riêng; độ nhạy chặn 99% được báo cáo riêng. Xem định nghĩa, giới hạn hoàn/hủy,
phương pháp chọn k và cách đọc xác suất trong [báo cáo](docs/REPORT.md).

Các script ETL, features và GMM từ hai PR vẫn có thể chạy riêng. GMM độc lập
mặc định trên `data/rfm.csv` là cấu hình lịch sử khác với pipeline chính.
Khi thay đầu vào dùng `python src/pipeline.py --help`; cần đủ khách để các
ứng viên GMM đạt điều kiện kích thước nhóm tối thiểu.

## Demo Streamlit

Dùng môi trường `.venv` hiện có, cài thêm thư viện demo:

```bash
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m streamlit run streamlit_app.py
```

Mở `http://localhost:8501`. Trên Windows, kích hoạt bằng
`.venv\Scripts\Activate.ps1`. Các kết quả đã được commit nên có thể mở demo
ngay; chỉ cần chạy `python src/pipeline.py` khi muốn tạo lại kết quả.

App có bốn phần tương ứng báo cáo nhóm:

- **Giới thiệu:** mục tiêu, dữ liệu, tổng quan nhóm và giá trị đóng góp.
- **EDA:** phân phối RFM tương tác, bật/tắt log, tương quan và thống kê làm sạch.
- **Modeling:** đổi chỉ số so sánh, xem chọn k, độ ổn định và độ nhạy.
- **Visualize:** lọc phân khúc/quốc gia, PCA tương tác, tìm khách, tải CSV,
  chân dung nhóm và nhập thử RFM để gán nhóm bằng model đã lưu.

App chỉ đọc đầu ra hiện hành và suy luận từ model, không huấn luyện lại khi
tương tác. Dữ liệu giả định nhập thử phải cùng cửa sổ và định nghĩa RFM;
đây chưa phải dự báo tương lai. Bộ lọc PCA không thay đổi các chỉ số đánh giá
mô hình toàn tập. Các thành phần và xác suất GMM có hệ nhãn riêng với K-Means.

Kiểm tra cả thao tác demo bằng `python -m unittest discover -s tests -v`
sau khi cài `requirements-demo.txt`. Xem [kịch bản demo](docs/DEMO.md).

## Nguồn dữ liệu

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository.
[DOI: 10.24432/C5BW33](https://doi.org/10.24432/C5BW33).
[Dữ liệu và mô tả gốc](https://archive.ics.uci.edu/dataset/352/online+retail),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Các bảng trong `data/` và `outputs/` là dữ liệu đã biến đổi từ bộ gốc. Project
này không sử dụng dữ liệu Bibica. Đề xuất kinh doanh cần thử nghiệm thực tế.
