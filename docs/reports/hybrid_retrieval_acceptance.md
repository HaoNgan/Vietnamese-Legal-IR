# B3 Hybrid Retrieval + RRF — Gate G4 Acceptance

## Phạm vi và bằng chứng

Thực nghiệm chạy offline trên Zalo 2021 validation đã khóa (61.425 văn bản, 256 query). Runner dùng predictions B0/B1/B2 sẵn có; kiểm tra baseline replay, artifact manifests, model revisions, checksum dữ liệu, predictions và FAISS mapping. Không chạy lại B0/B1/B2 và không đọc test qrels. RRF chỉ dùng thứ hạng, không cộng raw score.

- Code/config: `src/retrieval/fusion.py`, `experiments/B3_hybrid.py`, `configs/hybrid_rrf.yaml`.
- Kết quả chuẩn: `outputs/b3_hybrid_validation_g4_final/`; manifest liệt kê nguồn vào và hash các file đầu ra.
- Evaluator chung replay cấu hình chọn và đọc Top-50 thành công.

## So sánh hệ thống trên validation

| Hệ thống | Recall@10 | Recall@50 | MRR | MAP | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| B0 BM25 | 0,855469 | 0,949219 | 0,623093 | 0,623093 | 0,675143 |
| B1 BGE-M3 | 0,921875 | 0,968750 | 0,717058 | 0,717058 | 0,764762 |
| B2-A Vietnamese Embedding v2 | 0,968750 | 0,988281 | 0,837550 | 0,837550 | **0,869291** |
| B2-B Vietnamese Legal | 0,957031 | 0,968750 | 0,771034 | 0,771034 | 0,815662 |
| B3 chọn: BM25 + B2-A RRF, depth 20, k=20 | 0,960938 | 0,984375 | 0,786578 | 0,786578 | 0,828752 |

B3 được chọn có nDCG@10 cao hơn B0/B1 nhưng thấp hơn B2-A dense-only (0,869291); Recall@10/50 cũng thấp hơn B2-A lần lượt 0,007813/0,003906. Kết quả này không chứng minh Hybrid tốt hơn dense-only.

## Ablation và quy tắc chọn

Chạy đủ 36 cấu hình: BGE-M3, B2-A, B2-B × depth mỗi nhánh {20, 50, 100} × RRF `k` {20, 40, 60, 80}. Mỗi cấu hình được chọn bằng nDCG@10 validation trên toàn grid; hòa điểm theo MAP, MRR, Recall@10, Recall@50, k thấp hơn rồi depth thấp hơn. Quy tắc này đã được cố định trước khi ablation chính thức chạy. Không đặt ngưỡng depth tối thiểu khi chọn.

| Nhánh | Tốt nhất trong nhánh (depth, k) | Recall@10 | Recall@50 | MRR | nDCG@10 |
|---|---|---:|---:|---:|---:|
| BM25 + BGE-M3 | 100, 20 | 0,937500 | 0,972656 | 0,719095 | 0,771468 |
| BM25 + B2-A | **20, 20 — chọn toàn cục** | 0,960938 | 0,984375 | 0,786578 | 0,828752 |
| BM25 + B2-B | 100, 20 | 0,960938 | 0,980469 | 0,755249 | 0,804843 |

Bảng đầy đủ: `fusion_ablation.csv`; predictions từng cấu hình nằm trong `predictions/`. Cấu hình toàn cục ở `selected_config.json`. Top-50 được xuất riêng từ cùng nhánh B2-A và k=20, với depth 50 mỗi nhánh; `top50/selected_top50.csv` có 12.800 dòng và đúng 50 doc/query. Run Top-50 này là artifact phục vụ bước sau, không thay thế cấu hình đã chọn theo nDCG@10.

## Phân tích query và tài nguyên

Theo nDCG@10 từng query, so B3 đã chọn với phương pháp tốt hơn giữa BM25 và B2-A: 10 query cải thiện, 57 giảm, 189 không đổi. Không có nhãn loại query đáng tin cậy để phân tích theo nhóm. Đây là phân tích validation.

Fusion-only đo trên local Windows CPU, một lượt 256 query, không warm-up: 31,91 ms tổng, 0,124647 ms/query, p50 0,0982 ms, p95 0,202 ms. Không đo end-to-end retrieval. Latency BM25 được lấy từ run CPU; dense latency và GPU RAM lấy từ các run Kaggle T4; các số này không so sánh trực tiếp. Chi tiết tại `resource_report.json`.

## Kiểm thử và Gate G4

- `tests.test_fusion` + `tests.test_b3_hybrid`: 10/10 đạt; compile runner/tests đạt.
- Evaluator chung replay B3: 256/256 query, depth 24–40, metrics khớp selected config.
- Evaluator chung đọc Top-50: 256/256 query, depth 50.
- Full discovery suite chưa sạch: test BM25 lỗi import do PyTorch DLL (`c10.dll`/`shm.dll`, WinError 1114) qua `underthesea`; không đánh dấu regression suite PASS.

| Tiêu chí | Trạng thái | Bằng chứng |
|---|---|---|
| Công thức RRF, rank từ 1, dedup và tie deterministic | PASS | Unit tests `tests.test_fusion` |
| Validation predictions | PASS | 36 run, 256 query/run |
| Ablation và chọn config theo validation | PASS | `fusion_ablation.csv`, `selected_config.json` |
| Metric replay | PASS | `evaluator_replay.json` khớp metrics |
| Không dùng test qrels | PASS | Run config/manifest ghi validation và `test_qrels_used: false` |
| Tests B3 | PASS | 10/10 và compile |
| Regression suite đầy đủ | BLOCKED | PyTorch DLL không nạp trong môi trường local |
| Provenance / manifest | PASS | Dataset, inputs, runner, evaluator, outputs có hash |
| Top-50 candidates | PASS | 50/query, evaluator đọc được |

**Gate G4 tổng thể: NOT VERIFIED**, vì full regression suite chưa chạy sạch. Phần B3 offline đã có thể tái lập; artifact Top-50 sẵn sàng làm đầu vào cho giai đoạn reranking tiếp theo. Cross-encoder và retrieval end-to-end chưa được triển khai.