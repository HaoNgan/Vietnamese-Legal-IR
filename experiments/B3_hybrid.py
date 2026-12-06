"""Offline B3 BM25/dense hybrid retrieval with validation-only RRF ablation."""
from __future__ import annotations
import argparse, csv, hashlib, json, platform, sys, time
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.loaders import read_jsonl
from src.evaluation.evaluate_runs import load_qrels, load_run
from src.evaluation.metrics import query_metrics, reciprocal_rank_at_k
from src.retrieval.fusion import reciprocal_rank_fusion
EXPECTED_REVISIONS={"bge_m3":"5617a9f61b028005a4858fdac845db406aefb181","vietnamese_embedding_v2":"18b44161e041bf1d3a333ab5144b5b7b93f914d2","vnlegal_embedding":"1877cdfb54d8381fb1ac3e2a66ad4f7f8a29caea"}

METRICS = ("recall@10", "recall@50", "mrr", "map", "ndcg@10", "mrr@10")

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def load_rankings(path: Path, corpus_ids: set[str], expected_qids: set[str]) -> dict[str, list[str]]:
    runs = load_run(path, corpus_ids)
    if set(runs) != expected_qids:
        raise ValueError(f"{path}: qid coverage mismatch; missing={len(expected_qids-set(runs))}, extra={len(set(runs)-expected_qids)}")
    return runs

def evaluate(rankings: dict[str, list[str]], qrels: dict[str, dict[str, int]]) -> tuple[dict, dict]:
    per = {}
    for qid, labels in qrels.items():
        row = query_metrics(rankings.get(qid, []), labels)
        row["mrr@10"] = reciprocal_rank_at_k(rankings.get(qid, []), labels, 10)
        per[qid] = row
    avg = {m: sum(row[m] for row in per.values()) / len(per) for m in METRICS}
    return avg, per

def select_best(rows: list[dict]) -> dict:
    return sorted(rows,key=lambda r:(-r["ndcg@10"],-r["map"],-r["mrr"],-r["recall@10"],-r["recall@50"],r["rrf_k"],r["candidate_depth_each"]))[0]
def write_run(path: Path, rankings: dict[str, list[dict]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["qid", "doc_id", "rank", "score"])
        w.writeheader()
        for qid in sorted(rankings):
            for row in rankings[qid]:
                w.writerow({"qid": qid, **row})

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT/"configs/hybrid_rrf.yaml")
    ap.add_argument("--output-dir", type=Path)
    args = ap.parse_args()
    cfg_path = args.config.resolve(); cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    out = (args.output_dir or ROOT/cfg["output_dir"]).resolve()
    if out.exists(): raise FileExistsError(f"Refusing to overwrite existing B3 output: {out}")
    corpus_path=(ROOT/cfg["corpus"]).resolve(); queries_path=(ROOT/cfg["queries"]).resolve(); qrels_path=(ROOT/cfg["qrels"]).resolve()
    corpus_rows=read_jsonl(corpus_path); corpus_ids=[str(r["doc_id"]) for r in corpus_rows]; corpus_set=set(corpus_ids)
    if len(corpus_set)!=len(corpus_ids): raise ValueError("duplicate document IDs in corpus")
    query_rows=read_jsonl(queries_path); query_ids={str(r["qid"]) for r in query_rows}
    qrels=load_qrels(qrels_path); qids=set(qrels)
    if not qids <= query_ids: raise ValueError("validation qrels reference missing query text")
    if set(cfg["rrf_constants"]) != {20,40,60,80} or set(cfg["candidate_depths"]) != {20,50,100}:
        raise ValueError("ablation grid differs from the predeclared protocol")
    if cfg["selection_metric"] != "ndcg@10": raise ValueError("selection metric must remain locked to ndcg@10")

    src = {"B0/BM25": (ROOT/cfg["b0_predictions"]).resolve(),
           "B1/BGE-M3": (ROOT/cfg["b1_predictions"]).resolve()}
    for model in cfg["b2_models"]: src["B2/"+model]=(ROOT/cfg["b2_root"]/model/"predictions.csv").resolve()
    inputs={name:{"path":str(path.relative_to(ROOT)),"sha256":sha256(path)} for name,path in src.items()}
    extra_inputs={"B0/BM25_index":ROOT/"outputs/bm25_zalo_validation_20261028/bm25_index.pkl","B1/FAISS_index":ROOT/"outputs/b1_dense_validation/dense.faiss","B1/document_mapping":ROOT/"outputs/b1_dense_validation/dense.faiss.json"}
    for model in cfg["b2_models"]:
        md=ROOT/cfg["b2_root"]/model
        extra_inputs["B2/"+model+"/index"]=md/"dense.faiss"
        extra_inputs["B2/"+model+"/mapping"]=md/"dense.faiss.json"
    inputs.update({name:{"path":str(path.relative_to(ROOT)),"sha256":sha256(path)} for name,path in extra_inputs.items() if path.is_file()})
    runs={name:load_rankings(path,corpus_set,qids) for name,path in src.items()}
    # Verify saved dense indexes and mappings without requiring a local FAISS install.
    b1dir=ROOT/"outputs/b1_dense_validation"
    b1manifest=json.loads((b1dir/"artifact_manifest.json").read_text(encoding="utf-8"))
    for rel,meta in b1manifest["files"].items():
        f=b1dir/rel
        if not f.is_file() or f.stat().st_size!=meta["bytes"] or sha256(f)!=meta["sha256"]: raise ValueError(f"B1 manifest validation failed: {rel}")
    def verify_index(model_dir: Path, cfg: dict, model_key: str) -> None:
        index=model_dir/"dense.faiss"; mapping=model_dir/"dense.faiss.json"
        if not index.is_file() or not mapping.is_file(): raise FileNotFoundError(f"index/mapping missing for {model_key}")
        meta=json.loads(mapping.read_text(encoding="utf-8"))
        if meta.get("format")!="faiss.IndexFlatIP" or int(meta.get("dimension",0))!=1024: raise ValueError(f"invalid index metadata for {model_key}")
        if meta.get("document_ids")!=corpus_ids: raise ValueError(f"document ID mapping/order mismatch for {model_key}")
        for path, key, sizekey in ((index,"index_sha256","index_size_bytes"),(mapping,"mapping_sha256","mapping_size_bytes")):
            if sha256(path)!=cfg[key] or path.stat().st_size!=int(cfg[sizekey]): raise ValueError(f"{model_key} {key} mismatch")
    b1cfg=json.loads((b1dir/"run_config.json").read_text(encoding="utf-8"))
    if b1cfg.get("resolved_model_revision")!="5617a9f61b028005a4858fdac845db406aefb181": raise ValueError("B1 revision mismatch")
    verify_index(b1dir,{"index_sha256":b1cfg["index_sha256"],"index_size_bytes":b1cfg["index_bytes"],"mapping_sha256":b1cfg["mapping_sha256"],"mapping_size_bytes":b1cfg["mapping_bytes"]},"B1")
    for label,path in (("corpus",corpus_path),("queries",queries_path),("qrels",qrels_path)):
        if b1cfg.get("inputs_sha256",{}).get(label)!=sha256(path): raise ValueError(f"B1 {label} input hash mismatch")
    b2_manifest=json.loads((ROOT/"outputs/B2_ARTIFACT_SHA256.json").read_text(encoding="utf-8"))
    for rel,expected in b2_manifest.items():
        if rel.startswith("outputs/b2_embedding_comparison/"):
            artifact=ROOT/rel
            if not artifact.is_file() or sha256(artifact)!=expected: raise ValueError(f"B2 archive manifest mismatch: {rel}")
    for model in cfg["b2_models"]:
        md=ROOT/cfg["b2_root"]/model; rc=json.loads((md/"run_config.json").read_text(encoding="utf-8"))
        if rc.get("model_revision")!=EXPECTED_REVISIONS[model]: raise ValueError(f"{model} revision mismatch")
        if rc.get("corpus_sha256")!=sha256(corpus_path) or rc.get("queries_sha256")!=sha256(queries_path) or rc.get("qrels_sha256")!=sha256(qrels_path): raise ValueError(f"{model} input checksum mismatch")
        if sha256(md/"predictions.csv")!=rc.get("prediction_sha256"): raise ValueError(f"{model} prediction hash mismatch")
        verify_index(md,rc,model)
    # Validate baseline provenance and replay all source metrics using the shared metric definitions.
    b0_csv=(ROOT/cfg["b0_metrics"]).resolve()
    with b0_csv.open(encoding="utf-8-sig",newline="") as f: b0_rows={r["run_name"]:r for r in csv.DictReader(f)}
    if cfg["b0_run_name"] not in b0_rows: raise ValueError("selected BM25 run missing from baseline metrics")
    baselines=[]; baseline_per={}
    for name, run in runs.items():
        met, per=evaluate(run,qrels); baseline_per[name]=per
        if name=="B0/BM25":
            saved=b0_rows[cfg["b0_run_name"]]
            for m,col in (("recall@10","recall@10"),("recall@50","recall@50"),("map","map"),("ndcg@10","ndcg@10")):
                if abs(met[m]-float(saved[col]))>1e-6: raise ValueError(f"B0 replay mismatch: {m}")
        elif name=="B1/BGE-M3":
            b1cfg=json.loads((ROOT/cfg["b1_run_config"]).read_text(encoding="utf-8"))
            if b1cfg["resolved_model_revision"] != "5617a9f61b028005a4858fdac845db406aefb181": raise ValueError("B1 model revision mismatch")
            b1metrics=json.loads((ROOT/"outputs/b1_dense_validation/metrics_recomputed_local.json").read_text(encoding="utf-8"))["metrics_macro_average"]
            for m,v in b1metrics.items():
                if m in met and abs(met[m]-float(v))>1e-6: raise ValueError(f"B1 replay mismatch: {m}")
        else:
            model=name.split("/",1)[1]; mcfg=json.loads((ROOT/cfg["b2_root"]/model/"run_config.json").read_text(encoding="utf-8"))
            if mcfg["corpus_sha256"] != sha256(corpus_path) or mcfg["queries_sha256"] != sha256(queries_path) or mcfg["qrels_sha256"] != sha256(qrels_path): raise ValueError(f"{name} benchmark hash mismatch")
            if mcfg["validation_queries"] != len(qrels) or mcfg["corpus_documents"] != len(corpus_ids): raise ValueError(f"{name} coverage mismatch")
            for m,v in mcfg["metrics"].items():
                if m in met and abs(met[m]-float(v))>1e-6: raise ValueError(f"{name} metric replay mismatch: {m}")
        baselines.append({"system":name,**met})

    out.mkdir(parents=True)
    ablation=[]; ab_per={}; source_rows={}
    for dense_name in [n for n in runs if n!="B0/BM25"]:
        for depth in cfg["candidate_depths"]:
            for rrf_k in cfg["rrf_constants"]:
                start=time.perf_counter(); fused={}; latencies=[]
                for qid in sorted(qids):
                    query_start=time.perf_counter()
                    frows=reciprocal_rank_fusion([runs["B0/BM25"][qid],runs[dense_name][qid]],k=rrf_k,candidate_depths=[depth,depth],top_k=cfg["final_top_k"])
                    latencies.append((time.perf_counter()-query_start)*1000)
                    fused[qid]=frows
                elapsed=(time.perf_counter()-start)*1000
                ordered_latency=sorted(latencies)
                p50=ordered_latency[(len(ordered_latency)+1)//2-1]
                p95=ordered_latency[__import__("math").ceil(.95*len(ordered_latency))-1]
                rank_ids={qid:[r["doc_id"] for r in rows] for qid,rows in fused.items()}
                met,per=evaluate(rank_ids,qrels)
                key=f"{dense_name.replace('/','_')}_d{depth}_k{rrf_k}"
                pred=out/"predictions"/(key+".csv"); write_run(pred,fused)
                ablation.append({"run_id":key,"system":"B0+"+dense_name,"candidate_depth_each":depth,"union_upper_bound":2*depth,"returned_depth":min(cfg["final_top_k"],2*depth),"rrf_k":rrf_k,"fusion_ms_total":round(elapsed,3),"fusion_ms_per_query":round(elapsed/len(qids),6),"fusion_p50_ms":round(p50,6),"fusion_p95_ms":round(p95,6),**met,"prediction_path":str(pred.relative_to(ROOT))})
                ab_per[key]=per; source_rows[key]=rank_ids
    # Select by the locked primary metric; deterministic tie breaks were fixed in config before ablation.
    selected=select_best(ablation)
    selected_key=selected["run_id"]; selected_runs=source_rows[selected_key]
    candidate_export=next(r for r in ablation if r["system"]==selected["system"] and r["rrf_k"]==selected["rrf_k"] and int(r["candidate_depth_each"])>=int(cfg["required_top_n"]))
    candidate_export_runs=source_rows[candidate_export["run_id"]]
    write_run(out/"top50"/"selected_top50.csv",{q:[{"doc_id":d,"rank":i+1,"score":1.0/(i+1)} for i,d in enumerate(rows[:50])] for q,rows in candidate_export_runs.items()})
    # Per-query RQ2 against BM25 and the dense arm of the selected run.
    dense_name=selected["system"].replace("B0+","")
    rq=[]; deltas=[]
    for qid in sorted(qids):
        h=ab_per[selected_key][qid]; b=baseline_per["B0/BM25"][qid]; d=baseline_per[dense_name][qid]
        delta=h["ndcg@10"]-max(b["ndcg@10"],d["ndcg@10"])
        label="improved" if delta>1e-12 else "regressed" if delta< -1e-12 else "unchanged"
        rq.append({"qid":qid,"hybrid_ndcg@10":h["ndcg@10"],"bm25_ndcg@10":b["ndcg@10"],"dense_ndcg@10":d["ndcg@10"],"hybrid_delta_vs_best_single":delta,"category":label})
        deltas.append(delta)
    with (out/"per_query_rq2.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rq[0]));w.writeheader();w.writerows(rq)
    fields=list(ablation[0]);
    with (out/"fusion_ablation.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(ablation)
    with (out/"system_comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(baselines[0]));w.writeheader();w.writerows(baselines+[ {"system":selected["system"]+" RRF","recall@10":selected["recall@10"],"recall@50":selected["recall@50"],"mrr":selected["mrr"],"map":selected["map"],"ndcg@10":selected["ndcg@10"],"mrr@10":selected["mrr@10"]}])
    (out/"selected_config.json").write_text(json.dumps({"run_id":selected_key,"system":selected["system"],"rrf_k":selected["rrf_k"],"candidate_depth_each":selected["candidate_depth_each"],"prediction_path":selected["prediction_path"],"final_top_k":cfg["final_top_k"],"top50_export_run_id":candidate_export["run_id"],"top50_candidate_depth_each":candidate_export["candidate_depth_each"],"top50_path":"top50/selected_top50.csv","selection_metric":"ndcg@10","selection_tiebreak":cfg["selection_tiebreak"],"selected_metrics":{m:selected[m] for m in METRICS}},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"rq2_summary.json").write_text(json.dumps({"selected_run":selected_key,"comparison_baselines":["B0/BM25",dense_name],"query_count":len(rq),"improved":sum(r["category"]=="improved" for r in rq),"regressed":sum(r["category"]=="regressed" for r in rq),"unchanged":sum(r["category"]=="unchanged" for r in rq),"interpretation":"Per-query categories compare hybrid nDCG@10 with the better of BM25 and the selected dense arm; no unsupported query-type labels are assigned."},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    allmetrics={"queries":len(qrels),"candidate_depths":cfg["candidate_depths"],"rrf_constants":cfg["rrf_constants"],"source_replay":baselines,"selected":selected}
    (out/"metrics.json").write_text(json.dumps(allmetrics,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    b0_latency={"p50_ms":float(b0_rows[cfg["b0_run_name"]]["query_latency_ms_p50"]),"p95_ms":float(b0_rows[cfg["b0_run_name"]]["query_latency_ms_p95"]),"source":"saved BM25 CPU run; not directly comparable with GPU dense latency"}
    b2_runtime={}
    for model in cfg["b2_models"]:
        rc=json.loads((ROOT/cfg["b2_root"]/model/"run_config.json").read_text(encoding="utf-8"))
        b2_runtime[model]={"index_bytes":rc["index_size_bytes"],"mapping_bytes":rc["mapping_size_bytes"],"query_latency_ms":rc["query_latency_ms"],"peak_gpu_memory_bytes":rc.get("peak_gpu_memory_bytes"),"host_ram":"not recorded in B2 source artifact"}
    (out/"resource_report.json").write_text(json.dumps({"measurement":"offline fusion measured over 256 validation queries; no warm-up; one pass; wall-clock perf_counter","selected_fusion_ms_total":selected["fusion_ms_total"],"selected_fusion_ms_per_query":selected["fusion_ms_per_query"],"selected_fusion_p50_ms":selected["fusion_p50_ms"],"selected_fusion_p95_ms":selected["fusion_p95_ms"],"bm25_retrieval_latency":b0_latency,"b1_dense_latency":b1cfg.get("latency_ms"),"dense_index_bytes":{"B1":b1cfg.get("index_bytes"),"B1_mapping":b1cfg.get("mapping_bytes")},"B1_peak_working_set_bytes":b1cfg.get("peak_working_set_bytes"),"B1_peak_gpu_memory_bytes":b1cfg.get("gpu",{}).get("peak_allocated_bytes"),"B2":b2_runtime,"comparison_note":"BM25 latency was measured on local CPU and dense latency on Kaggle GPU; cross-system latency comparison is not valid. B3 did offline fusion only, so end-to-end hybrid latency and GPU use are not measured."},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    files={}
    for p in sorted(out.rglob("*")):
        if p.is_file(): files[str(p.relative_to(out)).replace('\\','/') ]={"bytes":p.stat().st_size,"sha256":sha256(p)}
    manifest={"schema_version":1,"benchmark":cfg["benchmark"],"dataset_revision":cfg["dataset_revision"],"split":cfg["split"],"corpus_documents":len(corpus_ids),"validation_queries":len(qrels),"test_qrels_used":False,"selection_metric":"ndcg@10","config_sha256":sha256(cfg_path),"input_artifacts":inputs,"dataset_sha256":{"corpus":sha256(corpus_path),"queries":sha256(queries_path),"qrels_validation":sha256(qrels_path)},"source_revisions":{"BGE-M3":"5617a9f61b028005a4858fdac845db406aefb181","Vietnamese_Embedding_v2":"18b44161e041bf1d3a333ab5144b5b7b93f914d2","Vietnamese_legal":"1877cdfb54d8381fb1ac3e2a66ad4f7f8a29caea"},"runtime":{"python":platform.python_version(),"platform":platform.platform(),"cpu_count":__import__('os').cpu_count()},"latency_scope":"offline fusion only; excludes BM25 retrieval, query encoding and dense retrieval","files":files}
    manifest["runner_sha256"]=sha256(Path(__file__))
    manifest["evaluator_metrics_sha256"]=sha256(ROOT/"src/evaluation/metrics.py")
    manifest["latency_measurement"]="offline fusion only; no warm-up; one full validation pass; end-to-end retrieval not measured"
    (out/"run_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(out),"selected":selected,"baseline_rows":baselines,"ablation_runs":len(ablation),"rq2":{"improved":sum(x['category']=='improved' for x in rq),"regressed":sum(x['category']=='regressed' for x in rq),"unchanged":sum(x['category']=='unchanged' for x in rq)},"fusion_latency_ms_per_query":selected['fusion_ms_per_query']},ensure_ascii=False,indent=2))

if __name__=="__main__": main()









