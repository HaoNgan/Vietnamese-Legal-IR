import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import B2_embedding_comparison as comparison


class B0ReplayTests(unittest.TestCase):
    def test_selected_bm25_is_replayed_with_shared_evaluator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            predictions = root / "bm25.csv"
            metrics = root / "bm25_metrics.csv"
            with predictions.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["qid", "doc_id", "rank", "score"])
                writer.writeheader()
                writer.writerows([
                    {"qid": "q1", "doc_id": "d1", "rank": 1, "score": 2.0},
                    {"qid": "q2", "doc_id": "d2", "rank": 1, "score": 1.0},
                    {"qid": "q2", "doc_id": "d3", "rank": 2, "score": 0.5},
                ])
            ndcg = (1.0 + 1.0 / math.log2(3)) / 2
            with metrics.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=[
                    "run_name", "recall@10", "recall@50", "map", "ndcg@10",
                    "query_latency_ms_p50", "query_latency_ms_p95",
                ])
                writer.writeheader()
                writer.writerow({"run_name": "selected", "recall@10": 1.0,
                                 "recall@50": 1.0, "map": 0.75, "ndcg@10": ndcg,
                                 "query_latency_ms_p50": 10, "query_latency_ms_p95": 20})
            config = {"baseline_b0_prediction": "bm25.csv", "baseline_b0_metrics": "bm25_metrics.csv",
                      "baseline_b0_run_name": "selected"}
            with patch.object(comparison, "ROOT", root):
                result = comparison.load_b0_result(config, {"d1", "d2", "d3"},
                                                   {"q1": {"d1": 1}, "q2": {"d3": 1}})
            self.assertEqual(result["model_key"], "bm25_b0")
            self.assertEqual(result["recall@10"], 1.0)
            self.assertEqual(result["mrr@10"], 0.75)
            self.assertEqual(result["latency_p95_ms"], 20)


if __name__ == "__main__":
    unittest.main()
