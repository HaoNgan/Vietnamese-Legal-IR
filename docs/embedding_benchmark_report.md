# Vietnamese Legal Retrieval — Embedding benchmark report

## Mục tiêu

So sánh BGE-M3 (B1), Vietnamese-specific embedding (B2-A) và legal-domain embedding (B2-B) trên cùng Zalo 2021 validation, giữ nguyên corpus, qrels, split và evaluator. Không dùng test qrels để chọn model hoặc cấu hình.

## Audit đầu vào

- B0 có BM25 index, predictions và validation metrics cho 9 cấu hình; prediction cấu hình chọn `k1=1.2, b=0.75` được phát lại qua evaluator chung để thêm B0 vào bảng B0/B1/B2. Cấu hình đã chọn là `k1=1.2, b=0.75`.
- B1 FAISS index nạp được với 61.425 vector, chiều 1.024, `IndexFlatIP`; mapping CID duy nhất theo thứ tự corpus.
- SHA-256 và kích thước của 9 artifact B1 khớp `artifact_manifest.json`.
- Chạy lại evaluator trên 25.600 dòng predictions và 256 validation qrels cho kết quả khớp artifact: Recall@10 `0.921875`, Recall@50 `0.968750`, MRR `0.717058`, MAP `0.717058`, nDCG@10 `0.764762`.
- Validation qrels trỏ tới query/corpus hợp lệ; split test không được nạp vào experiment.

## Model cards và cấu hình

Các model ID và revision được pin trong `configs/embedding_comparison.yaml`.

| Model | Revision | Output | Max sequence | Pooling / normalization | Prefix |
|---|---|---:|---:|---|---|
| BAAI/bge-m3 | `5617a9f61b028005a4858fdac845db406aefb181` | 1.024 | 8.192 | checkpoint CLS + Normalize; encoder giữ L2 normalization | Không |
| AITeamVN/Vietnamese_Embedding_v2 | `18b44161e041bf1d3a333ab5144b5b7b93f914d2` | 1.024 | 2.048 | checkpoint CLS + Normalize; encoder giữ L2 normalization | Không |
| YuITC/vietnamese-embedding-vn-legal | `1877cdfb54d8381fb1ac3e2a66ad4f7f8a29caea` | 1.024 | 512 | checkpoint CLS + Normalize; encoder giữ L2 normalization | Không |

SentenceTransformer module configs được kiểm tra trước khi chạy: cả ba checkpoint có pooling CLS và Normalize. Model cards dùng raw text trong ví dụ retrieval, không định nghĩa query/document prefix. Encoder B2 kiểm tra dimension và module contract khi tải checkpoint; checkpoint không bị thay thế nếu không tương thích.

Nguồn model cards: [BGE-M3](https://huggingface.co/BAAI/bge-m3), [Vietnamese Embedding v2](https://huggingface.co/AITeamVN/Vietnamese_Embedding_v2), [Vietnamese legal embedding](https://huggingface.co/YuITC/vietnamese-embedding-vn-legal).

## Đã triển khai

- Thêm model registry/config, B2 experiment runner, model/corpus-specific sharding, metadata FAISS, predictions có model ID/snippet, per-query metrics và báo cáo so sánh/delta/examples.
- B1 index và predictions chỉ đọc/tái sử dụng; B2 artifact lưu ở folder riêng.
- Thêm MRR@10 vào evaluator chung mà không đổi metric legacy `mrr`.
- Thêm preflight chỉ đọc để kiểm tra source data, revisions, B1 checksums, ID mapping, FAISS metric và replay metric trước khi tải weights.
- Thêm kiểm tra max length, prefixes, normalization, model pooling/dimension contract; thêm unit tests cho các đường xử lý này.

## Kết quả thực nghiệm Kaggle (Zalo validation)

Chạy thực tế trên GPU Tesla T4, 61.425 văn bản corpus và 256 query validation; B1 FAISS index được tái sử dụng. Mỗi B2 model mới được mã hóa toàn corpus để xây dựng index riêng. Các metric dưới đây lấy từ output JSON của lần chạy Kaggle hoàn tất ngày 15/11/2026.

| Metric | BM25 (B0) | BGE-M3 (B1) | Vietnamese Embedding (B2-A) | Legal Embedding (B2-B) |
|---|---:|---:|---:|
| Recall@10 | 0.855469 | 0.921875 | **0.968750** | 0.957031 |
| Recall@50 | 0.949219 | 0.968750 | **0.988281** | 0.968750 |
| MRR@10 | 0.617532 | 0.714171 | **0.836393** | 0.770016 |
| nDCG@10 | 0.675143 | 0.764762 | **0.869291** | 0.815662 |
| MAP | 0.623093 | 0.717058 | **0.837550** | 0.771034 |
| Latency p50 (ms/query) | 199.713† | 55.141 | 55.165 | 55.488 |
| Latency p95 (ms/query) | 388.226† | 62.531 | 61.429 | 62.270 |
| Thời gian mã hóa corpus (giây) | — | 5294.886* | 5839.599 | **4280.740** |
| Thời gian tạo FAISS index (giây) | — | 0.506 | 0.469 | 0.513 |
| Dung lượng index (byte) | 91,617,306‡ | 251,596,845 | 251,596,845 | 251,596,845 |
| VRAM đỉnh quan sát được (byte) | — | 2,282,567,680 | 4,761,724,928 | 4,761,724,928 |

\* Thời gian mã hóa BGE-M3 được kế thừa từ cấu hình chạy B1 đã lưu, không mã hóa lại corpus trong lượt so sánh. Latency dense đo cả encode query và FAISS search. Index size là file FAISS, chưa cộng file mapping JSON.
† BM25 latency là lần tái lập trên máy CPU local; dense latency đo trên Kaggle GPU T4 nên không so trực tiếp tốc độ giữa lexical và dense.
‡ BM25 là kích thước file index pickle đã lưu; định dạng khác FAISS nên đây chỉ là dung lượng artifact.

| So với B1 | B2-A: chênh lệch tuyệt đối (tương đối) | B2-B: chênh lệch tuyệt đối (tương đối) |
|---|---:|---:|
| Recall@10 | +0.046875 (+5.08%) | +0.035156 (+3.81%) |
| Recall@50 | +0.019531 (+2.02%) | +0.000000 (+0.00%) |
| MRR@10 | +0.122222 (+17.12%) | +0.055845 (+7.82%) |
| nDCG@10 | +0.104529 (+13.67%) | +0.050900 (+6.66%) |
| MAP | +0.120492 (+16.80%) | +0.053976 (+7.53%) |

### Nhận xét

- **Theo metric:** cả hai mô hình chuyên biệt cao hơn BGE-M3 trên Recall@10, MRR@10, nDCG@10 và MAP ở validation này. B2-A cao nhất ở mọi metric chất lượng đã báo cáo; B2-B tăng Recall@10 nhưng Recall@50 bằng B1.
- **Xếp hạng:** B2-A có MRR@10 và nDCG@10 cao nhất, phù hợp với việc relevant documents được xếp cao hơn trung bình theo các metric này. Chưa có phân tích significance test nên không diễn giải chênh lệch là có ý nghĩa thống kê.
- **Chi phí:** latency query p50 gần như ngang nhau (khoảng 55 ms); p95 của cả hai B2 thấp hơn B1 trong lượt đo. B2-A tốn thời gian mã hóa corpus lâu hơn B1 khoảng 10.3% theo thời gian đã lưu, còn B2-B thấp hơn khoảng 19.2%. Kết quả phụ thuộc runtime GPU và cấu hình batching.
- **Tài nguyên:** VRAM đỉnh quan sát cho B2 cao hơn B1; không có số đo RAM hệ thống. File FAISS bằng nhau vì cả ba index đều 61.425 vector, 1.024 chiều, float32.
- **Query ví dụ:** runner báo đã sinh `reports/query_examples.md` trong `/kaggle/working`, nhưng trang Version #1 hiện ghi Output `0 files`; file ví dụ chưa được lưu thành artifact tải xuống. Không trích query cụ thể khi chưa đọc được file đó.
- **Giới hạn:** chỉ đánh giá 256 query validation của Zalo AI Legal Text Retrieval 2021, không dùng test qrels. Không khái quát kết quả này sang test hoặc dữ liệu khác.

## Verification hiện tại (24/11/2026)

- `python -m py_compile ...`: các module B2/retrieval/evaluation biên dịch thành công.
- `python -m unittest discover -s tests -v`: **17/17 test passed**, gồm BM25, dense retrieval, FAISS mapping/save-load và evaluator/metrics.
- `python -m src.data.prepare_g1 --verify`: khóa dữ liệu đạt; 6 artifact đã xử lý và 7 artifact nguồn được xác minh.
- `python -m experiments.B2_embedding_comparison --preflight`: thành công với trạng thái `cpu_only`; xác nhận 61.425 corpus documents, 256 validation queries, revisions model khớp, B1 hashes hợp lệ và evaluator replay khớp. Thiết bị local là CPU, không có CUDA.
- Kaggle Version #1 trước đó đã chạy B2-A/B2-B và tạo kết quả trong runtime; Output của version đó báo `0 files`, do đó chưa giữ predictions/index/report như downloadable artifacts.
- Đã gửi **Kaggle Version #4 (Save & Run All, GPU T4 x2)** ngày 24/11/2026. Trạng thái quan sát gần nhất là `Queued`; chưa có lần chạy mới và chưa thể xác nhận ZIP/artifacts.

## Giới hạn môi trường và trạng thái

Máy local chỉ có CPU. Preflight và smoke tests chạy được, nhưng full-corpus embedding 61.425 tài liệu cho hai B2 models cần GPU và có thể mất nhiều giờ trên CPU; không chạy encode full corpus tại local. Kaggle Version #4 đang chờ GPU.

Kết quả metric thật của lần chạy Kaggle Version #1 được ghi tại `outputs/reports/embedding_comparison.csv` và trong báo cáo này. **Bảng so sánh và kết quả đánh giá đã có; đầu ra B2 tái lập (predictions, per-query metrics, FAISS index/mapping) chưa được giữ lại ở local hoặc trong output Kaggle Version #1.** Version #4 chứa cell kiểm tra/đóng gói artifacts sau khi experiment hoàn thành. Mốc embedding chỉ được xác nhận hoàn tất khi version này chạy thành công và các artifact đầu ra được kiểm tra.

Notebook Kaggle B1 do người dùng cung cấp không truy cập được từ công cụ web/API của phiên này. Muốn căn chỉnh trực tiếp với notebook đó, cần có file `.ipynb` xuất ra hoặc output đã tải về từ Kaggle; không cần gửi thông tin đăng nhập hay token.
