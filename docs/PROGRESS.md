# Tiến độ đồ án

Đồ án xây dựng công cụ tìm văn bản pháp luật tiếng Việt. Người dùng nhập câu hỏi; hệ thống tìm các văn bản liên quan và xếp chúng theo mức độ phù hợp.

## Đã thực hiện

| Mốc | Việc đã làm | Kết quả |
|---|---|---|
| G0 | Chạy thử Boolean, TF-IDF, BM25 trên tập con BKAI/YuITC | Kiểm tra được truy vấn Top-K và evaluator; metric tính trên 100 query. |
| G1 | Chuẩn hóa benchmark Zalo, kiểm tra dữ liệu và khóa split/evaluator | Corpus 61.425 văn bản; 2.300 query train, 256 validation, 640 test. |
| G2 / B0 | Chạy BM25 trên corpus Zalo và so sánh 9 cấu hình bằng validation | Chọn `k1=1.2, b=0.75` theo nDCG@10. |
| G3 / B1 | Encode toàn corpus bằng BGE-M3, lập FAISS và chạy validation | Có 61.425 vector, mapping CID, predictions, metric và latency. |
| G4 / B3 | Hợp nhất offline BM25 + dense bằng RRF; ablation 36 cấu hình validation | B3 artifacts và Top-50 đã tạo; Gate G4 NOT VERIFIED do full regression suite lỗi PyTorch DLL. |

## Kết quả chính trên validation Zalo

| Phương pháp | Recall@10 | Recall@50 | MRR | MAP | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| B0 BM25 | 0,855469 | 0,949219 | 0,623093 | 0,623093 | 0,675143 |
| B1 BGE-M3 + FAISS | 0,921875 | 0,968750 | 0,717058 | 0,717058 | 0,764762 |

Các điểm số dùng cùng 256 query validation và evaluator. B1 cao hơn B0 trong lần đánh giá này; chưa có kết quả trên test nên không kết luận cho test. Latency B0 và B1 đo trên môi trường khác nhau, không dùng để so sánh tốc độ.

G0 dùng subset BKAI/YuITC riêng, nên không so sánh trực tiếp metric G0 với kết quả Zalo.

## Mở kết quả và bằng chứng

- G0 Top-5 thủ công: [g0_topk_evidence.md](g0_topk_evidence.md), cùng log và CSV trong `docs/evidence/`.
- BM25 B0: `outputs/bm25_zalo_validation_20261028/metrics_comparison.csv`.
- Dense B1: `outputs/b1_dense_validation/` — FAISS index, CID mapping, predictions, metrics và cấu hình chạy.
- Kiểm tra nghiệm thu B1: [g3_acceptance.md](reports/g3_acceptance.md).
- Dữ liệu đã khóa: `data/processed/benchmarks/zalo_2021/manifest.json` và `configs/g1_data_lock.json`.

## Phần chưa triển khai

Chưa đánh giá 640 query test. B3 offline đã chạy; retrieval end-to-end, Cross-Encoder reranking và Web/API chưa triển khai. Sơ đồ kiến trúc chỉ minh họa luồng dự kiến, không phải bằng chứng các phần đó đã chạy.

## B2 — So sánh embedding

- B0/B1/B2 được đánh giá trên cùng 256 query Zalo validation; B2 dùng Vietnamese Embedding v2 và Vietnamese Legal, tái sử dụng B1 index.
- Artifact B2 đã được phục hồi từ `B2_validation_reproducibility.zip`, kiểm tra SHA-256 theo manifest và đặt tại `outputs/b2_embedding_comparison/`.
- B2-A: Recall@10 0.968750, Recall@50 0.988281, MRR@10 0.836393, nDCG@10 0.869291. B2-B: 0.957031, 0.968750, 0.770016, 0.815662.
- Không dùng test qrels; chi tiết ở `docs/embedding_benchmark_report.md`.

## B3 — Hybrid Retrieval + RRF (30/11/2026)

- Đã thêm `src/retrieval/fusion.py`, runner `experiments/B3_hybrid.py` và config `configs/hybrid_rrf.yaml`. Dùng predictions có sẵn; không chạy lại B0/B1/B2.
- Đã kiểm tra ID coverage, B1 manifest, B2 manifest, model revisions và dataset hashes trước khi fusion.
- Chạy 36 cấu hình: ba dense sources × candidate depth 20/50/100 mỗi nhánh × RRF k=20/40/60/80. Chọn theo nDCG@10, trên toàn bộ grid.
- Selected: BM25 + Vietnamese Embedding v2, depth 20, k=20. Recall@10 0.960938, Recall@50 0.984375, MRR/MAP 0.786578, nDCG@10 0.828752. B2-A dense-only cao hơn nDCG@10 (0.869291).
- Có predictions từng cấu hình, bảng ablation, system comparison, RQ2 query analysis, Top-50, evaluator replay, resource report và manifest tại `outputs/b3_hybrid_validation_g4_final/`.
- B3 tests 10/10 và compile đạt. Full suite chưa chạy sạch do test BM25 bị lỗi PyTorch DLL khi import `underthesea`; Gate G4 là NOT VERIFIED cho đến khi regression suite chạy qua. Xem `docs/reports/hybrid_retrieval_acceptance.md`.
