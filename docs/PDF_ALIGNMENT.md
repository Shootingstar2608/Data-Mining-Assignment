# Đối chiếu project với main.pdf

Project lấy phần phương pháp và bảng chi tiết ở **Chương 3 của main.pdf** làm
chuẩn. Model được huấn luyện lại từ dữ liệu, không sửa nhãn hoặc chỉ số thủ công.
`results/pr1_snapshot/` là mốc độc lập dùng trong kiểm tra hồi quy.

## Cấu hình được tái lập

| Nội dung PDF | Cấu hình / đầu ra của project |
| --- | --- |
| Mục 3.3, Bảng 8 | RFM: `qcut(rank(method="first"), 5)`, CustomerID tăng dần; `outputs/tables/rfm_segment_profiles.csv` |
| Bảng 9, Hình 7 | K-Means k=2–10, n_init=20, seed 42; `outputs/tables/kmeans_selection.csv` |
| Bảng 10 | K-Means k=3/4/5, 10 seed 0–9, so với seed 0; `outputs/tables/kmeans_seed_stability.csv` |
| Mục 3.5, Hình 8 | GMM full covariance, reg_covar=0.1, n_init=5, seed 42, k=2–8; `outputs/tables/gmm_selection.csv`, `outputs/figures/gmm_bic.png` |
| Mục 3.5, Bảng 11 | GMM so sánh giữ k=4; `outputs/model/gmm_k4.joblib`, `outputs/tables/gmm_k4_profiles.csv` |
| Hình 9 | Ward k=4; dendrogram 30 nhánh cuối |
| Hình 10 | ARI giữa bốn phương pháp; `outputs/tables/model_agreement.csv`, `outputs/figures/model_agreement.png` |
| Bảng 12 | Hồ sơ K-Means k=5; `outputs/tables/kmeans_k5_profiles.csv` |
| Hình 14 | Thành phần RFM trong mỗi nhóm K-Means; `outputs/figures/rfm_vs_kmeans.png` |

Bảng so sánh chính chỉ gồm RFM scoring, K-Means k=4, GMM k=4 và Ward k=4.
Silhouette tương ứng xấp xỉ **0.0978 / 0.3388 / 0.3282 / 0.3066**.
GMM k=4 có BIC **29,779.54**, số khách theo nhóm giá trị giảm dần
**235 / 1,633 / 218 / 2,234**; khoảng **51.4%** khách có xác suất lớn nhất dưới 0.7.
ARI K-Means/GMM xấp xỉ **0.4337**, GMM/Ward xấp xỉ **0.6358**
(giá trị đầy đủ được tính lại trong CSV).

Các biểu đồ được sinh lại có thể khác màu, phông chữ và bố cục của PDF;
mục tiêu đối chiếu là dữ liệu, cấu hình và số liệu. Các ảnh PDF không được
chép ngược vào outputs để thay thế kết quả tính toán.

## Phân tích bổ sung

`outputs/gmm_bic/` vẫn giữ phân tích GMM độc lập: k=2–10, bốn dạng covariance,
lọc ứng viên hội tụ/đủ kích thước nhóm, fit cuối với 30 khởi tạo. Đây là một
cấu hình khác; kết quả 8 nhóm của phần này không được đưa vào bảng so sánh
chính hoặc dùng làm nguồn cho Hình 8 của PDF. Demo và báo cáo ghi rõ phạm vi này.
`outputs/tables/seed_stability.csv` là kiểm tra bổ sung mọi cặp của năm seed,
khác phép kiểm tra 10 seed so với seed 0 ở Bảng 10.

## Các mâu thuẫn nội bộ PDF

Không thể làm project khớp đồng thời mọi con số trong PDF:

- Chương 3/Bảng 11 dùng RFM Silhouette khoảng 0.098; Mục 5.1 ghi 0.11.
  Project theo Bảng 11.
- Mục 5.1 có kết quả GMM BIC 8 nhóm, nhóm nhỏ nhất 69 khách từ cấu hình bổ sung;
  Mục 3.5 dùng GMM k=4, n_init=5 và BIC chỉ làm chẩn đoán.
- Mục 3.4.2/Bảng 10 kiểm tra 10 seed so với seed đầu; Mục 5.1 nêu ngưỡng
  0.986 từ phép kiểm tra năm seed theo mọi cặp. Project lưu hai bảng riêng.

Hình 3–4 dùng `data/online_retail_clean.csv` (bảng mua hợp lệ trước khi loại
trùng và tinh chỉnh mã sản phẩm), không phải chi tiêu ròng của 4,320 khách.
Ví dụ tháng 11/2011 có 1,161,817.38 GBP và 2,657 hóa đơn; Anh chiếm 82.01%.

## Kiểm tra

```bash
python src/pipeline.py
python -m unittest discover -s tests -v
python src/verify_project.py
```

Tests so nhãn RFM, K-Means, GMM, Ward, xác suất GMM và các chỉ số với mốc
PR1 của PDF; verifier đối chiếu model đã lưu với dữ liệu và bảng kết quả.
