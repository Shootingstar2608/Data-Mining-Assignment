# Phân khúc khách hàng Online Retail

Báo cáo được tạo tự động bằng `python src/pipeline.py`. Nguồn số liệu hiện hành
là `outputs/tables/` và `outputs/run_summary.json`; các bản PR lưu trong `results/`
và notebook snapshot chỉ dùng tham khảo lịch sử.

## 1. Bài toán và phạm vi

Phân nhóm khách hàng theo hành vi mua trong kỳ để đề xuất chăm sóc và marketing.
Đây là học không giám sát: không có nhãn khách hàng chuẩn để tính accuracy.
Kết quả mô tả hành vi lịch sử, chưa chứng minh hiệu quả của chiến dịch.

Dữ liệu gốc: [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail),
tệp `Online Retail.xlsx` đi kèm repo. Kỳ quan sát thực tế: **2010-12-01 08:26:00**
đến **2011-12-09 12:50:00**. Đơn vị tiền của dữ liệu là bảng Anh (GBP).

## 2. Làm sạch và định nghĩa đặc trưng

| Chỉ tiêu | Số lượng |
| --- | --- |
| Raw transaction rows | 541909 |
| Clean purchase rows | 397884 |
| Duplicate purchase rows removed | 5192 |
| Product purchase rows | 391150 |
| Cancelled product rows | 8506 |
| Gross RFM customers | 4338 |
| Customers before positive-net filter | 4334 |
| Final customers | 4320 |

Loại dòng thiếu CustomerID, hóa đơn hủy khỏi bảng mua, số lượng/giá không dương,
dòng trùng và mã ngoài quy tắc sản phẩm `^\d{5}`. Quy tắc mã hàng là giả định
làm sạch của project, cần rà soát lại khi áp dụng cho nguồn dữ liệu khác.
Giao dịch hoàn/hủy lấy từ dữ liệu gốc: mã hóa đơn C, số lượng âm, giá dương,
cùng quy tắc sản phẩm và loại trùng.

- **Recency:** số ngày từ lần mua gần nhất đến thời điểm mua hợp lệ cuối + 1 ngày.
- **Frequency:** số hóa đơn mua hợp lệ khác nhau; chưa giảm khi hoàn một phần đơn.
- **Monetary:** tổng giá trị mua hợp lệ trừ giá trị hoàn/hủy ghi nhận trong kỳ,
  làm tròn hai chữ số; giữ khách có giá trị cuối dương.
- Tenure, AvgOrderValue, UniqueProducts, TotalItems, ReturnRate và Country dùng
  mô tả nhóm, không đưa vào ma trận phân cụm chính.

Monetary là **chi tiêu ròng ghi nhận trong kỳ**, không phải lợi nhuận. Không có
đối soát từng dòng hoàn với hóa đơn mua; hoàn của đơn trước kỳ vẫn có thể bị trừ.
Recency/Frequency mô tả hoạt động mua, không khẳng định khách đã giữ lại sản phẩm.

## 3. Khám phá và tiền xử lý

RFM có phân phối lệch; dùng `log1p` rồi `StandardScaler` để cân bằng thang đo.
Cả mô hình và metrics chính dùng **cùng 4,320 khách, cùng thứ tự ID,
cùng ba đặc trưng và không chặn ngoại lệ**. Tất cả dữ liệu được dùng để mô tả
phân khúc hiện tại; đây không phải đánh giá khả năng dự báo tương lai.

![Phân phối](../outputs/figures/rfm_distributions.png)

RFM scoring là baseline quy tắc. Các giá trị được xếp hạng bằng
`rank(method="first")` trước khi chia năm mức bằng `qcut`.
Mỗi mức có số khách bằng nhau; các giá trị bằng nhau có thể nhận điểm khác nhau
theo thứ tự dòng. Pipeline cố định thứ tự CustomerID tăng dần, đúng cấu hình
Chương 3 của `main.pdf`.

| RFM_Segment | CustomerCount | RecencyMedian | FrequencyMedian | MonetaryMedian | TotalMonetary | CustomerShare | MonetaryShare |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hibernating | 1072 | 219.0000 | 1.0000 | 274.0100 | 429,774.1600 | 0.2481 | 0.0520 |
| Loyal | 814 | 29.0000 | 5.0000 | 1,677.0000 | 2,198,451.0900 | 0.1884 | 0.2658 |
| Champions | 630 | 5.0000 | 8.0000 | 2,549.4650 | 4,192,123.3800 | 0.1458 | 0.5069 |
| At Risk | 592 | 135.0000 | 3.0000 | 665.1600 | 601,768.5800 | 0.1370 | 0.0728 |
| Potential Loyalists | 477 | 17.0000 | 2.0000 | 503.7600 | 319,955.5600 | 0.1104 | 0.0387 |
| About to Sleep | 347 | 52.0000 | 1.0000 | 316.8800 | 152,296.6200 | 0.0803 | 0.0184 |
| Need Attention | 187 | 51.0000 | 2.0000 | 617.6500 | 154,720.1400 | 0.0433 | 0.0187 |
| Promising | 96 | 22.0000 | 1.0000 | 223.8650 | 33,433.6600 | 0.0222 | 0.0040 |
| Can't Lose Them | 64 | 105.0000 | 7.0000 | 2,099.1750 | 171,744.8000 | 0.0148 | 0.0208 |
| New | 41 | 7.0000 | 1.0000 | 248.0800 | 15,369.3300 | 0.0095 | 0.0019 |

## 4. Mô hình và cách chọn

K-Means khảo sát k=2–10, xét inertia, silhouette, Davies–Bouldin, độ ổn định
và khả năng diễn giải. k=4 là cấu hình kinh doanh được chọn để có bốn nhóm hành động;
không khẳng định k=4 tối ưu tuyệt đối trên mọi chỉ số.

GMM k=4 dùng full covariance, reg_covar=0.1, 5 lần khởi tạo và seed 42, đúng
Mục 3.5 của `main.pdf`. Biểu đồ BIC khảo sát k=2–8 với cùng cấu hình; k=8 có
BIC thấp nhất trong miền khảo sát nhưng chỉ là chẩn đoán, không dùng chọn số
nhóm cho bảng so sánh chính. Ward dùng k=4, dendrogram hiển thị 30 nhánh cuối.

![BIC GMM — Hình 8](../outputs/figures/gmm_bic.png)

| k | BIC | AIC |
| --- | --- | --- |
| 2 | 29,980.7679 | 29,859.7187 |
| 3 | 29,699.9906 | 29,515.2313 |
| 4 | 29,779.5401 | 29,531.0707 |
| 5 | 29,792.4322 | 29,480.2527 |
| 6 | 29,864.7911 | 29,488.9015 |
| 7 | 29,946.6684 | 29,507.0686 |
| 8 | 29,532.8991 | 29,029.5892 |

![Chọn k](../outputs/figures/kmeans_selection.png)

## 5. Kết quả so sánh

Silhouette, Davies–Bouldin và Calinski–Harabasz dưới đây tính trên **toàn bộ**
ma trận chung. Silhouette càng cao, DB càng thấp, CH càng cao càng thuận lợi
theo tiêu chí tương ứng; các chỉ số này không đo thành công kinh doanh.

| Model | Components | Silhouette | DaviesBouldin | CalinskiHarabasz | SmallestSegment | LargestSegment | SmallestShare | LargestShare |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RFM scoring | 10 | 0.0978 | 1.5422 | 1,145.2381 | 41 | 1072 | 0.0095 | 0.2481 |
| K-Means k=4 | 4 | 0.3388 | 1.0124 | 3,330.8602 | 685 | 1622 | 0.1586 | 0.3755 |
| GMM k=4 | 4 | 0.3282 | 0.8903 | 2,570.0526 | 218 | 2234 | 0.0505 | 0.5171 |
| Ward k=4 | 4 | 0.3066 | 1.0394 | 2,780.2228 | 210 | 2195 | 0.0486 | 0.5081 |

![So sánh](../outputs/figures/model_comparison.png)

![Mức trùng khớp — Hình 10](../outputs/figures/model_agreement.png)

| ModelA | ModelB | ARI |
| --- | --- | --- |
| RFM scoring | K-Means k=4 | 0.3952 |
| RFM scoring | GMM k=4 | 0.2766 |
| RFM scoring | Ward k=4 | 0.2936 |
| K-Means k=4 | GMM k=4 | 0.4337 |
| K-Means k=4 | Ward k=4 | 0.4822 |
| GMM k=4 | Ward k=4 | 0.6358 |

K-Means chạy 10 seed (0–9) ở k=3, 4, 5; so với seed 0, đúng Bảng 10 của PDF:

| k | MeanARI | MinimumARI | Seeds | ReferenceSeed |
| --- | --- | --- | --- | --- |
| 3 | 0.9901 | 0.9822 | 10 | 0 |
| 4 | 0.9954 | 0.9813 | 10 | 0 |
| 5 | 0.9795 | 0.9364 | 10 | 0 |

Hồ sơ phương án k=5 (Bảng 12):

| KMeans_k5 | CustomerCount | RecencyMedian | FrequencyMedian | MonetaryMedian | TenureMedian |
| --- | --- | --- | --- | --- | --- |
| 0 | 316 | 5.0000 | 16.0000 | 6,156.0950 | 366.0000 |
| 1 | 959 | 16.0000 | 6.0000 | 1,791.8400 | 289.0000 |
| 2 | 1015 | 81.0000 | 3.0000 | 975.5400 | 268.0000 |
| 3 | 838 | 24.0000 | 2.0000 | 346.6000 | 49.0000 |
| 4 | 1192 | 212.0000 | 1.0000 | 236.4800 | 239.0000 |

Hồ sơ GMM k=4:

| GMM_Cluster | CustomerCount | RecencyMedian | FrequencyMedian | MonetaryMedian |
| --- | --- | --- | --- | --- |
| 0 | 235 | 4.0000 | 19.0000 | 7,272.7500 |
| 1 | 1633 | 24.0000 | 5.0000 | 1,545.1400 |
| 2 | 218 | 7.0000 | 2.0000 | 339.8650 |
| 3 | 2234 | 124.0000 | 1.0000 | 324.9250 |

Tỷ lệ khách có xác suất GMM lớn nhất dưới 0,7:
**51.4%**.

Độ ổn định qua năm seed (0–4), tính ARI cho mọi cặp, không phụ thuộc hoán vị nhãn:

| Model | min | median |
| --- | --- | --- |
| GMM k=4 | 0.9200 | 0.9703 |
| K-Means k=4 | 0.9861 | 1.0000 |

Phân tích bổ sung trong `outputs/gmm_bic/` dùng cấu hình riêng: khảo sát 2–10
thành phần, bốn dạng covariance, mô hình cuối 30 lần khởi tạo. Đây không phải
cấu hình của Hình 8 hoặc GMM k=4 trong PDF và không nằm trong bảng so sánh chính.
Độ nhạy của phân tích bổ sung theo regularization:

| reg_covar | n_components | covariance_type | bic | smallest_segment | eligible_candidates |
| --- | --- | --- | --- | --- | --- |
| 0.0300 | 10 | diag | 27,456.3181 | 66 | 33 |
| 0.0500 | 8 | full | 28,701.8381 | 80 | 35 |
| 0.1000 | 8 | full | 29,532.8991 | 65 | 28 |
| 0.2000 | 4 | full | 30,723.7462 | 474 | 15 |

Với cấu hình BIC chọn và 10 lần khởi tạo, năm seed cho ARI cặp thấp nhất
**0.6461**, trung vị
**0.7035**. Đây là kiểm tra khởi tạo riêng;
mô hình GMM BIC cuối dùng 30 lần khởi tạo. Số nhóm BIC chọn nhạy với regularization,
vì vậy không tự động dùng số nhóm này làm phân khúc kinh doanh cuối.

K-Means k=4 được giữ làm mô hình chính nhờ sự cân bằng giữa chất lượng phân cụm,
kích thước nhóm, độ ổn định và khả năng diễn giải. GMM k=4 là đối chiếu trực tiếp;
GMM BIC là phân tích bổ sung ở số nhóm khác. RFM scoring có số nhóm khác nên
metrics chỉ cung cấp ngữ cảnh, không xem là cuộc so sánh cùng độ chi tiết.

## 6. Chân dung và hành động

| Segment | CustomerCount | RecencyMedian | FrequencyMedian | MonetaryMedian | TenureMedian | CustomerShare | MonetaryShare |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VIP | 685 | 8.0000 | 10.0000 | 3,622.9500 | 358.0000 | 0.1586 | 0.6406 |
| Trung thanh tiem nang | 1185 | 52.0000 | 4.0000 | 1,315.7200 | 281.0000 | 0.2743 | 0.2397 |
| Khach moi | 828 | 17.0000 | 2.0000 | 448.6050 | 65.0000 | 0.1917 | 0.0527 |
| Ngu dong | 1622 | 177.0000 | 1.0000 | 290.2950 | 219.5000 | 0.3755 | 0.0670 |

![PCA](../outputs/figures/kmeans_pca.png)

![Tỷ trọng](../outputs/figures/customer_value_shares.png)

![Thành phần RFM — Hình 14](../outputs/figures/rfm_vs_kmeans.png)

Tên VIP, Ngủ đông, Khách mới và Trung thành tiềm năng là nhãn mô tả tương đối
trong tập dữ liệu. "Khách mới" là nhóm có tenure ngắn hơn nhóm trung gian còn lại,
không đảm bảo từng khách đều mới mua lần đầu. Các tên trong CSV viết không dấu.

| Segment | CustomerCount | ActionHypothesis | KPI |
| --- | --- | --- | --- |
| VIP | 685 | Giu chan, quyen loi thanh vien, gioi thieu khach | Repeat purchase rate; retention; contribution margin |
| Trung thanh tiem nang | 1185 | Nhac mua lai, cross-sell, uu dai theo nguong | Repeat purchase rate; net spend; margin |
| Khach moi | 828 | Onboarding, thu nghiem uu dai lan mua thu hai | Second purchase within 60 days |
| Ngu dong | 1622 | Thu nghiem win-back chi phi thap | Reactivation rate; cost per reactivated customer |

Các hành động là giả thuyết. Cần thử nghiệm có nhóm đối chứng, kiểm soát chi phí,
biên lợi nhuận và đo KPI trước khi triển khai diện rộng. GMM_Confidence là xác suất
hậu nghiệm theo GMM, không phải độ chắc chắn của nhãn K-Means hoặc nhãn marketing.

## 7. Giới hạn và bước tiếp theo

- Dữ liệu lịch sử của một nhà bán lẻ; không suy rộng trực tiếp cho doanh nghiệp khác.
- Nhiều khách Frequency=1; cấu trúc rời rạc và ngoại lệ ảnh hưởng GMM.
- Tên nhóm và k=4 có yếu tố phán đoán; ranh giới nhóm không phải sự thật cố định.
- Kiểm tra seed đánh giá khởi tạo, chưa thay thế bootstrap và kiểm tra theo thời gian.
- Để triển khai: đánh giá trên kỳ sau, theo dõi drift và thay đổi nhóm; RFM cho khách
  mới phải dùng cùng cửa sổ thời gian và định nghĩa nghiệp vụ trước khi suy luận.

`outputs/tables/preprocessing_sensitivity.csv` kiểm tra riêng tác động chặn phân vị 99%
đối với K-Means k=4. Các kết quả GMM chặn 99% từ PR cũ được giữ riêng trong `results/`;
không trộn các metrics khác ma trận vào bảng so sánh chính.

| Preprocessing | ARI_vs_uncapped | Components | Silhouette | DaviesBouldin | CalinskiHarabasz | SmallestSegment | LargestSegment | SmallestShare | LargestShare |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No cap | 1.0000 | 4 | 0.3388 | 1.0124 | 3,330.8602 | 685 | 1622 | 0.1586 | 0.3755 |
| 99% upper cap | 0.9132 | 4 | 0.3378 | 1.0129 | 3,480.9444 | 739 | 1550 | 0.1711 | 0.3588 |

## 8. Tái lập và xác minh

Chạy `python src/pipeline.py`, sau đó `python src/verify_project.py`.
Fingerprint CSV chuẩn hóa LF/CRLF, vẫn phát hiện thay đổi nội dung.
`outputs/run_summary.json` ghi phiên bản thư viện; `requirements-lock.txt` khóa
môi trường đã kiểm tra. Model lưu bằng joblib chỉ được nạp từ nguồn tin cậy.

Nguồn dữ liệu: Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning
Repository. [DOI](https://doi.org/10.24432/C5BW33),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Các bảng đặc trưng và
kết quả của project là bản biến đổi từ dữ liệu gốc.
