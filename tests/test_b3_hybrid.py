import csv, tempfile, unittest, yaml
from pathlib import Path
from src.retrieval.fusion import reciprocal_rank_fusion
from experiments.B3_hybrid import select_best
from src.evaluation.evaluate_runs import load_run

class B3EvaluatorCompatibilityTests(unittest.TestCase):
    def test_fused_predictions_follow_shared_run_schema(self):
        rows=reciprocal_rank_fusion([["d2","d1"],["d1","d3"]],k=20,top_k=3)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"run.csv"
            with path.open("w",newline="",encoding="utf-8-sig") as f:
                w=csv.DictWriter(f,fieldnames=["qid","doc_id","rank","score"]);w.writeheader()
                for row in rows: w.writerow({"qid":"q1",**row})
            loaded=load_run(path,{"d1","d2","d3"})
        self.assertEqual(loaded,{"q1":["d1","d2","d3"]})

    def test_b3_config_uses_locked_validation_only(self):
        config=yaml.safe_load((Path(__file__).resolve().parents[1]/"configs/hybrid_rrf.yaml").read_text(encoding="utf-8"))
        self.assertEqual(config["split"],"validation")
        self.assertTrue(config["qrels"].endswith("qrels_validation.jsonl"))
        self.assertEqual(config["selection_metric"],"ndcg@10")
        self.assertEqual(set(config["candidate_depths"]),{20,50,100})
    def test_selection_is_deterministic_by_locked_metric_across_full_grid(self):
        rows=[{"candidate_depth_each":20,"rrf_k":20,"ndcg@10":0.99,"map":0.99,"mrr":0.99,"recall@10":1,"recall@50":1},
              {"candidate_depth_each":50,"rrf_k":40,"ndcg@10":0.8,"map":0.7,"mrr":0.7,"recall@10":0.8,"recall@50":0.9},
              {"candidate_depth_each":100,"rrf_k":20,"ndcg@10":0.8,"map":0.7,"mrr":0.7,"recall@10":0.8,"recall@50":0.9}]
        self.assertEqual(select_best(rows)["candidate_depth_each"],20)
        self.assertEqual(select_best(rows),select_best(rows))
    def test_top50_candidate_export_depth(self):
        rows=reciprocal_rank_fusion([[f"a{i}" for i in range(100)],[f"b{i}" for i in range(100)]],k=60,top_k=50)
        self.assertEqual(len(rows),50)
        self.assertEqual([r["rank"] for r in rows],list(range(1,51)))

if __name__=="__main__": unittest.main()


