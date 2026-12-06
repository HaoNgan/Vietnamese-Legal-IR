"""Compare BGE-M3 and Vietnamese/legal embedding models on locked Zalo validation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.loaders import read_jsonl
from src.evaluation.evaluate_runs import load_qrels, load_run
from src.evaluation.metrics import query_metrics, reciprocal_rank_at_k
from src.retrieval.dense import DenseEncoder, encode_corpus_sharded, retrieve, shard_encoding_timing
from src.retrieval.faiss_index import FaissVectorIndex


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def metrics_for_run(run_path: Path, corpus_ids: set[str], qrels: dict[str, dict[str, int]]) -> tuple[dict, list[dict]]:
    rankings = load_run(run_path, corpus_ids)
    unknown_qids = set(rankings) - set(qrels)
    if unknown_qids:
        raise ValueError(f"Predictions include unknown qids: {sorted(unknown_qids)[:5]}")
    per_query = []
    for qid, labels in qrels.items():
        values = query_metrics(rankings.get(qid, []), labels)
        values["mrr@10"] = reciprocal_rank_at_k(rankings.get(qid, []), labels, 10)
        per_query.append({"qid": qid, **values})
    metric_names = {**query_metrics([], next(iter(qrels.values()))), "mrr@10": 0.0}
    averaged = {name: sum(row[name] for row in per_query) / len(per_query) for name in metric_names}
    return averaged, per_query


def read_metrics(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["metrics_macro_average"]


def load_b0_result(config: dict, corpus_ids: set[str], qrels: dict[str, dict[str, int]]) -> dict:
    """Replay the validation-selected BM25 run through this experiment's evaluator."""
    pred_path = (ROOT / config["baseline_b0_prediction"]).resolve()
    metrics_path = (ROOT / config["baseline_b0_metrics"]).resolve()
    run_name = config["baseline_b0_run_name"]
    if not pred_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(f"B0 baseline artifacts are missing: {pred_path}, {metrics_path}")
    with metrics_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["run_name"]: row for row in csv.DictReader(stream)}
    if run_name not in rows:
        raise ValueError(f"Selected B0 run {run_name!r} is absent from {metrics_path}")
    metrics, per_query = metrics_for_run(pred_path, corpus_ids, qrels)
    if {row["qid"] for row in per_query} != set(qrels):
        raise ValueError("B0 prediction file does not cover the locked validation qrels")
    saved = rows[run_name]
    for metric in ("recall@10", "recall@50", "map", "ndcg@10"):
        if abs(metrics[metric] - float(saved[metric])) > 1e-6:
            raise ValueError(f"B0 {metric} does not reproduce from saved predictions")
    return {
        "model_key": "bm25_b0", "model": "BM25 (B0)", **metrics,
        "latency_p50_ms": float(saved["query_latency_ms_p50"]),
        "latency_p95_ms": float(saved["query_latency_ms_p95"]),
        "corpus_embedding_seconds": None, "faiss_build_seconds": None,
        "index_size_bytes": None, "mapping_size_bytes": None,
        "device": "CPU (BM25 saved run)", "peak_gpu_memory_bytes": None,
        "prediction_file": str(pred_path),
        "latency_comparison_note": "Measured on the BM25 host; not directly comparable to Kaggle GPU latency.",
    }


def verify_b1_artifacts(b1_dir: Path, corpus_ids: list[str], config: dict) -> dict:
    manifest = json.loads((b1_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        path = b1_dir / name
        if not path.is_file() or path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"B1 artifact fails manifest validation: {path}")
    run_config = json.loads((b1_dir / "run_config.json").read_text(encoding="utf-8"))
    spec = next(model for model in config["models"] if model["key"] == "bge_m3")
    if run_config.get("model") != spec["model_name"] or run_config.get("resolved_model_revision") != spec["revision"]:
        raise ValueError("Saved B1 model ID/revision does not match comparison configuration")
    index = FaissVectorIndex.load(b1_dir / "dense.faiss")
    if index.document_ids != corpus_ids:
        raise ValueError("B1 vector-to-document mapping differs from the locked corpus order")
    if index.dimension != int(run_config["embedding_dimension"]):
        raise ValueError("B1 FAISS dimension differs from its recorded run configuration")
    return {"index": index, "run_config": run_config,
            "metrics": read_metrics(b1_dir / "metrics.json"),
            "predictions": b1_dir / "predictions.csv"}


def make_encoder(spec: dict, config: dict) -> DenseEncoder:
    return DenseEncoder(
        spec["model_name"], revision=spec["revision"], device=config.get("device"),
        max_seq_length=int(spec["max_seq_length"]), query_prefix=spec.get("query_prefix", ""),
        document_prefix=spec.get("document_prefix", ""),
    )


def verify_model_contract(encoder: DenseEncoder, spec: dict) -> tuple[int, list[str]]:
    dimension = int(encoder.model.get_sentence_embedding_dimension())
    if dimension != int(spec["embedding_dimension"]):
        raise ValueError(f"{spec['model_name']} dimension {dimension} != expected {spec['embedding_dimension']}")
    modules = list(encoder.model._modules.values())
    module_names = [type(module).__name__ for module in modules]
    if not any("pooling" in name.lower() for name in module_names):
        raise ValueError(f"{spec['model_name']} has no SentenceTransformer pooling module: {module_names}")
    if not any("normalize" in name.lower() for name in module_names):
        raise ValueError(f"{spec['model_name']} checkpoint lacks its documented Normalize module: {module_names}")
    pooling_module = next(module for module in modules if "pooling" in type(module).__name__.lower())
    has_cls = bool(getattr(pooling_module, "pooling_mode_cls_token", False))
    pooling_mode = getattr(pooling_module, "pooling_mode", None)
    if not has_cls and pooling_mode != "cls":
        raise ValueError(f"{spec['model_name']} pooling does not match configured CLS pooling")
    return dimension, module_names


def write_predictions(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model_id", "qid", "doc_id", "rank", "score", "title", "snippet"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_examples(path: Path, predictions: dict[str, list[dict]], queries: dict[str, str]) -> None:
    keys = list(predictions)
    divergent = []
    for qid in queries:
        tops = {model: predictions[model].get(qid, [{}])[0].get("doc_id") for model in keys}
        if len(set(tops.values())) > 1:
            divergent.append(qid)
    selected = divergent[:10] or list(queries)[:10]
    lines = ["# Embedding comparison query examples", "",
             "Selected from validation queries where model Top-1 results differ (up to 10).", ""]
    for qid in selected:
        lines.extend([f"## {qid}", "", f"**Query:** {queries[qid]}", ""])
        for model in keys:
            results = predictions[model].get(qid, [])[:5]
            lines.append(f"### {model}")
            for row in results:
                snippet = " ".join(str(row.get("snippet", "")).split())[:350]
                lines.append(f"{row['rank']}. `{row['doc_id']}` (score {float(row['score']):.6f}) — {snippet}")
            lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def preflight(config: dict, config_path: Path) -> dict:
    for key in ("corpus", "queries", "qrels", "manifest", "baseline_b1_dir"):
        path = (ROOT / config[key]).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Required input missing: {path}")
    corpus_rows = read_jsonl((ROOT / config["corpus"]).resolve())
    ids = [str(row["doc_id"]) for row in corpus_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Locked corpus contains duplicate document IDs")
    qrels = load_qrels((ROOT / config["qrels"]).resolve())
    query_rows = read_jsonl((ROOT / config["queries"]).resolve())
    query_map = {str(row["qid"]): str(row["query"]) for row in query_rows}
    missing_qids = set(qrels) - query_map.keys()
    if missing_qids:
        raise ValueError(f"Validation qrels reference missing query text: {sorted(missing_qids)[:5]}")
    missing_docs = {doc for labels in qrels.values() for doc, rel in labels.items() if rel > 0} - set(ids)
    if missing_docs:
        raise ValueError(f"Validation qrels reference missing corpus IDs: {sorted(missing_docs)[:5]}")
    b1 = verify_b1_artifacts((ROOT / config["baseline_b1_dir"]).resolve(), ids, config)
    input_hashes = b1["run_config"].get("inputs_sha256", {})
    for key, path in (("corpus", config["corpus"]), ("queries", config["queries"]), ("qrels", config["qrels"])):
        if input_hashes.get(key) != sha256((ROOT / path).resolve()):
            raise ValueError(f"Saved B1 {key} checksum differs from configured benchmark input")
    if b1["index"].index.metric_type != 0:
        raise ValueError("Saved B1 index is not inner-product FAISS")
    replay_metrics, _ = metrics_for_run(b1["predictions"], set(ids), qrels)
    for name, value in b1["metrics"].items():
        if name in replay_metrics and abs(float(replay_metrics[name]) - float(value)) > 1e-6:
            raise ValueError(f"Saved B1 {name} metric does not reproduce from predictions/qrels")
    model_info = []
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        for spec in config["models"]:
            info = api.model_info(spec["model_name"], revision=spec["revision"], files_metadata=True)
            total = sum((getattr(getattr(item, "lfs", None), "size", None)
                         or getattr(item, "size", 0) or 0) for item in info.siblings)
            model_info.append({"model": spec["model_name"], "revision": info.sha,
                               "configured_revision_matches": info.sha == spec["revision"],
                               "reported_repository_bytes": total,
                               "max_seq_length": spec["max_seq_length"],
                               "query_prefix": spec.get("query_prefix", ""),
                               "document_prefix": spec.get("document_prefix", "")})
    except Exception as exc:
        model_info = [{"error": f"Hub metadata lookup failed: {type(exc).__name__}: {exc}"}]
    packages = {}
    for package in ("torch", "sentence-transformers", "faiss-cpu", "numpy"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    try:
        import torch
        torch_runtime = {"import_ok": True, "cuda_available": bool(torch.cuda.is_available()),
                         "cuda_version": torch.version.cuda,
                         "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}
    except Exception as exc:
        torch_runtime = {"import_ok": False, "cuda_available": False,
                         "error": f"{type(exc).__name__}: {exc}"}
    model_revisions_valid = bool(model_info) and all(
        item.get("configured_revision_matches") is True for item in model_info
    )
    return {
        "status": ("blocked_runtime" if not torch_runtime["import_ok"] or not packages["sentence-transformers"]
                   or not model_revisions_valid else
                   "ready_gpu" if torch_runtime["cuda_available"] else "cpu_only"),
        "config": str(config_path), "config_sha256": sha256(config_path),
        "benchmark": config["benchmark"], "split": config["split"],
        "corpus_documents": len(ids), "validation_queries": len(qrels),
        "qrels_documents_exist": True, "test_qrels_used": False,
        "b1_artifact_hashes_valid": True,
        "b1_index_vectors": int(b1["index"].index.ntotal), "b1_dimension": b1["index"].dimension,
        "b1_metrics": b1["metrics"], "b1_evaluator_replay": replay_metrics,
        "models": model_info, "packages": packages,
        "runtime": torch_runtime, "python": platform.python_version(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/embedding_comparison.yaml")
    parser.add_argument("--preflight", action="store_true", help="Validate locked data, B1 artifacts and model revisions without loading weights")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild B2 indexes instead of reusing matching model/corpus artifacts")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow full-corpus encoding on CPU; this is expected to be very slow")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    report = preflight(config, config_path)
    if args.preflight:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if report["status"] == "cpu_only" and not args.allow_cpu:
        raise RuntimeError("No CUDA GPU is available. Run this full-corpus comparison on Kaggle GPU, or pass --allow-cpu deliberately.")
    if report["status"] == "blocked_runtime":
        raise RuntimeError("Embedding runtime is not ready; run with --preflight for exact package/GPU diagnostics")

    import torch
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    corpus_path = (ROOT / config["corpus"]).resolve()
    query_path = (ROOT / config["queries"]).resolve()
    qrels_path = (ROOT / config["qrels"]).resolve()
    out_root = (ROOT / config["output_dir"]).resolve()
    corpus = read_jsonl(corpus_path)
    corpus_ids = [str(row["doc_id"]) for row in corpus]
    corpus_ids_set = set(corpus_ids)
    documents = {str(row["doc_id"]): row for row in corpus}
    query_rows = read_jsonl(query_path)
    queries_all = {str(row["qid"]): str(row["query"]) for row in query_rows}
    qrels = load_qrels(qrels_path)
    queries = {qid: queries_all[qid] for qid in qrels}
    b1_saved = verify_b1_artifacts((ROOT / config["baseline_b1_dir"]).resolve(), corpus_ids, config)

    b0_row = load_b0_result(config, corpus_ids_set, qrels)
    comparison_rows = [b0_row]
    dense_rows = []
    rankings_by_model: dict[str, dict[str, list[dict]]] = {}
    b1_reference_metrics = b1_saved["metrics"]
    for spec in config["models"]:
        key = spec["key"]
        model_dir = out_root / key
        model_dir.mkdir(parents=True, exist_ok=True)
        encoder = make_encoder(spec, config)
        try:
            dimension, module_names = verify_model_contract(encoder, spec)
            if dimension <= 0:
                raise ValueError(f"Model has invalid embedding dimension: {dimension}")
            index_path = ((ROOT / config["baseline_b1_dir"]).resolve() / "dense.faiss"
                          if key == "bge_m3" else model_dir / "dense.faiss")
            index_build_seconds = 0.0
            corpus_encoding_seconds = 0.0
            model_build_seconds = 0.0
            if key == "bge_m3":
                index = b1_saved["index"]
                if index.dimension != dimension:
                    raise ValueError(f"B1 index dimension {index.dimension} != model output dimension {dimension}")
                corpus_encoding_seconds = float((b1_saved["run_config"].get("corpus_shard_timing") or {}).get("encoder_seconds") or 0.0)
                index_build_seconds = float(b1_saved["run_config"].get("faiss_index_build_and_save_seconds") or 0.0)
            else:
                corpus_hash = sha256(corpus_path)
                expected = {"model_id": spec["model_name"], "model_revision": spec["revision"],
                            "corpus_sha256": corpus_hash, "max_seq_length": int(spec["max_seq_length"]),
                            "query_prefix": spec.get("query_prefix", ""),
                            "document_prefix": spec.get("document_prefix", ""),
                            "normalization": "L2", "similarity": "cosine",
                            "pooling": "checkpoint SentenceTransformer modules"}
                index = None
                if not args.force_rebuild and index_path.is_file():
                    try:
                        candidate = FaissVectorIndex.load(index_path)
                        if (candidate.document_ids == corpus_ids and candidate.dimension == dimension
                                and all(candidate.metadata.get(k) == v for k, v in expected.items())):
                            index = candidate
                    except (OSError, ValueError, KeyError):
                        index = None
                if index is None:
                    build_start = time.perf_counter()
                    vectors, mapped_ids = encode_corpus_sharded(
                        encoder, corpus, model_dir / "embedding_shards",
                        batch_size=int(spec.get("batch_size", config["batch_size"])),
                        shard_size=int(config["shard_size"]),
                    )
                    if mapped_ids != corpus_ids or vectors.shape != (len(corpus), dimension):
                        raise ValueError("B2 embeddings do not align with the locked corpus IDs/dimension")
                    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3):
                        raise ValueError("B2 model vectors are not normalized for IndexFlatIP")
                    shard_timing = shard_encoding_timing(model_dir / "embedding_shards", len(corpus), int(config["shard_size"]))
                    corpus_encoding_seconds = float(shard_timing["encoder_seconds"] or 0.0)
                    faiss_start = time.perf_counter()
                    index = FaissVectorIndex.build(vectors, corpus_ids, metadata=expected)
                    index.save(index_path)
                    index_build_seconds = time.perf_counter() - faiss_start
                    model_build_seconds = time.perf_counter() - build_start
                    del vectors
                else:
                    stored_run = model_dir / "run_config.json"
                    previous = json.loads(stored_run.read_text(encoding="utf-8")) if stored_run.is_file() else {}
                    corpus_encoding_seconds = float(previous.get("corpus_embedding_seconds") or 0.0)
                    index_build_seconds = float(previous.get("faiss_build_seconds") or 0.0)
                    model_build_seconds = 0.0

            if index.index.metric_type != 0:  # FAISS_METRIC_INNER_PRODUCT == 0
                raise ValueError("Comparison requires FAISS IndexFlatIP / inner-product cosine search")
            if index.document_ids != corpus_ids:
                raise ValueError("Vector-to-document mapping differs from locked corpus order")
            rows, latencies = retrieve(encoder, index, queries, int(config["top_k"]))
            for row in rows:
                doc = documents[row["doc_id"]]
                row["model_id"] = spec["model_name"]
                row["title"] = str(doc.get("title", ""))
                row["snippet"] = " ".join(str(doc.get("text", "")).split())[:500]
            pred_path = model_dir / "predictions.csv"
            write_predictions(pred_path, rows)
            metrics, per_query = metrics_for_run(pred_path, corpus_ids_set, qrels)
            if key == "bge_m3":
                for metric in ("recall@10", "recall@50", "mrr", "map", "ndcg@10"):
                    if abs(metrics[metric] - b1_reference_metrics[metric]) > 1e-6:
                        raise ValueError(f"B1 regression: recomputed {metric} does not match saved baseline")
                if set(load_run(pred_path, corpus_ids_set).keys()) != set(qrels):
                    raise ValueError("B1 reproduction missed one or more validation queries")
            with (model_dir / "per_query_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(per_query[0]))
                writer.writeheader(); writer.writerows(per_query)
            runtime_device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            gpu_memory = int(torch.cuda.max_memory_allocated(0)) if torch.cuda.is_available() else None
            model_config = {
                "model_id": spec["model_name"], "model_revision": spec["revision"],
                "max_seq_length": encoder.max_seq_length,
                "query_prefix": spec.get("query_prefix", ""), "document_prefix": spec.get("document_prefix", ""),
                "pooling": "checkpoint-defined SentenceTransformer modules",
                "loaded_module_types": module_names,
                "normalization": "L2 via SentenceTransformer encode(normalize_embeddings=True)",
                "embedding_dimension": dimension, "faiss": "IndexFlatIP",
                "corpus_documents": len(corpus), "validation_queries": len(qrels),
                "top_k": int(config["top_k"]), "batch_size": int(spec.get("batch_size", config["batch_size"])),
                "shard_size": int(config["shard_size"]), "seed": seed,
                "corpus_sha256": sha256(corpus_path), "queries_sha256": sha256(query_path),
                "qrels_sha256": sha256(qrels_path), "index_path": str(index_path),
                "index_sha256": sha256(index_path), "index_size_bytes": index_path.stat().st_size,
                "mapping_sha256": sha256(index_path.with_suffix(index_path.suffix + ".json")),
                "mapping_size_bytes": index_path.with_suffix(index_path.suffix + ".json").stat().st_size,
                "corpus_embedding_seconds": corpus_encoding_seconds,
                "model_build_seconds_this_run": round(model_build_seconds, 3),
                "faiss_build_seconds_this_run": round(index_build_seconds, 3),
                "query_latency_ms": {"p50": round(percentile(latencies, .50), 3),
                                     "p95": round(percentile(latencies, .95), 3),
                                     "scope": "query embedding plus FAISS search"},
                "device": runtime_device, "peak_gpu_memory_bytes": gpu_memory,
                "python": platform.python_version(),
                "sentence_transformers": importlib.metadata.version("sentence-transformers"),
                "torch": importlib.metadata.version("torch"), "faiss": importlib.metadata.version("faiss-cpu"),
                "prediction_file": str(pred_path), "prediction_sha256": sha256(pred_path),
                "metrics": metrics,
            }
            (model_dir / "run_config.json").write_text(json.dumps(model_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            rankings_by_model[key] = {}
            with pred_path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                for row in reader:
                    rankings_by_model[key].setdefault(row["qid"], []).append(row)
            dense_rows.append({"model_key": key, "model": spec["label"], **metrics,
                                    "latency_p50_ms": model_config["query_latency_ms"]["p50"],
                                    "latency_p95_ms": model_config["query_latency_ms"]["p95"],
                                    "corpus_embedding_seconds": corpus_encoding_seconds,
                                    "faiss_build_seconds": index_build_seconds,
                                    "index_size_bytes": index_path.stat().st_size,
                                    "mapping_size_bytes": index_path.with_suffix(index_path.suffix + ".json").stat().st_size,
                                    "device": runtime_device, "peak_gpu_memory_bytes": gpu_memory})
        finally:
            encoder.close()
            del encoder
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    report_dir = out_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    comparison_rows.extend(dense_rows)
    fields = list(dict.fromkeys(field for row in comparison_rows for field in row))
    with (report_dir / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(comparison_rows)
    b1 = next(row for row in comparison_rows if row["model_key"] == "bge_m3")
    deltas = []
    for row in comparison_rows:
        if row["model_key"] not in {"vietnamese_embedding_v2", "vnlegal_embedding"}:
            continue
        delta = {"model": row["model"]}
        for metric in ("recall@10", "recall@50", "mrr@10", "ndcg@10", "map"):
            absolute = row[metric] - b1[metric]
            delta[f"{metric}_delta_abs"] = absolute
            delta[f"{metric}_delta_pct"] = (100 * absolute / b1[metric]) if b1[metric] else None
        deltas.append(delta)
    (report_dir / "comparison.json").write_text(json.dumps({"preflight": report,
        "results": comparison_rows, "deltas_vs_b1": deltas,
        "notes": ["All quality metrics use the locked Zalo validation qrels.",
                  "MRR@10 is reported in addition to legacy run-depth MRR.",
                  "BM25 latency was measured on its saved CPU host and is not directly comparable to Kaggle GPU timings.",
                  "No test qrels were loaded by this experiment."]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    build_examples(report_dir / "query_examples.md", rankings_by_model, queries)
    print(json.dumps({"comparison_csv": str(report_dir / "comparison.csv"),
                      "comparison_json": str(report_dir / "comparison.json"),
                      "examples": str(report_dir / "query_examples.md"),
                      "results": comparison_rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"Embedding comparison failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
