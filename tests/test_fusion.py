import unittest
from src.retrieval.fusion import reciprocal_rank_fusion

class ReciprocalRankFusionTests(unittest.TestCase):
    def test_formula_and_rank_start(self):
        rows=reciprocal_rank_fusion([["a","b"],["b","c"]],k=10)
        self.assertEqual([r["doc_id"] for r in rows],["b","a","c"])
        self.assertEqual([r["rank"] for r in rows],[1,2,3])
        self.assertAlmostEqual(rows[0]["score"],1/11+1/12)
        self.assertAlmostEqual(rows[1]["score"],1/11)

    def test_missing_document_and_duplicate_counted_once(self):
        rows=reciprocal_rank_fusion([["a","a","b"],["c"]],k=1)
        scores={r["doc_id"]:r["score"] for r in rows}
        self.assertEqual(scores,{"a":0.5,"b":1/3,"c":0.5})
        self.assertEqual(len(rows),3)

    def test_per_retriever_depth_and_final_topk(self):
        rows=reciprocal_rank_fusion([["a","b","c"],["x","b"]],k=10,candidate_depths=[2,1],top_k=2)
        self.assertEqual([r["doc_id"] for r in rows],["a","x"])

    def test_empty_ranking_unequal_lengths_and_deterministic_ties(self):
        nonempty=reciprocal_rank_fusion([[],["z","a"]],k=5)
        self.assertEqual([r["doc_id"] for r in nonempty],["z","a"])
        tied=reciprocal_rank_fusion([["z"],["a"]],k=5)
        self.assertEqual([r["doc_id"] for r in tied],["a","z"])
        self.assertEqual(tied,reciprocal_rank_fusion([["z"],["a"]],k=5))
        self.assertEqual(reciprocal_rank_fusion([["x"]],top_k=50)[0]["rank"],1)

    def test_mapping_rows_ignore_raw_scores(self):
        rows=reciprocal_rank_fusion([[{"doc_id":"d1","rank":1,"score":999},{"doc_id":"d2","rank":2,"score":0.1}],["d2"]],k=60)
        self.assertEqual(rows[0]["doc_id"],"d2")
        self.assertAlmostEqual(rows[0]["score"],1/62+1/61)

    def test_rejects_invalid_inputs(self):
        for kwargs in ({"k":0},{"top_k":0},{"candidate_depths":[1,2]}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError): reciprocal_rank_fusion([["x"]],**kwargs)
        with self.assertRaises(ValueError): reciprocal_rank_fusion([])
        with self.assertRaises(ValueError): reciprocal_rank_fusion([[None]])

if __name__=="__main__": unittest.main()
