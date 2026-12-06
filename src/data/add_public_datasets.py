"""Download and normalize the YuITC retrieval and kiethuynhanh QA datasets.

The two sources are stored independently from the locked Zalo benchmark. Raw
Parquet files and normalized JSONL files are generated under data/raw and
data/processed/public respectively; manifests record source revisions/hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "yuitc": "YuITC/Vietnamese-Legal-Documents",
    "kiethuynhanh": "kiethuynhanh/vnlegal-dataset",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def download(repo: str, revision: str, filename: str, local_dir: Path) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(
        repo_id=repo, repo_type="dataset", revision=revision,
        filename=filename, local_dir=str(local_dir),
    ))


def add_yuitc(revision: str, raw_root: Path, output_root: Path) -> dict:
    repo = SOURCES["yuitc"]
    raw = raw_root / "yuitc"
    out = output_root / "yuitc"
    files = {name: download(repo, revision, f"{name}.parquet", raw)
             for name in ("corpus", "train", "test")}

    corpus_table = pq.read_table(files["corpus"])
    if not {"cid", "text"}.issubset(corpus_table.column_names):
        raise ValueError(f"Unexpected YuITC corpus schema: {corpus_table.schema}")
    corpus = [{"doc_id": str(row["cid"]), "text": row["text"] or ""}
              for row in corpus_table.select(["cid", "text"]).to_pylist()]
    ids = [row["doc_id"] for row in corpus]
    if len(ids) != len(set(ids)):
        raise ValueError("YuITC corpus contains duplicate cid values")
    corpus_ids = set(ids)
    dump_jsonl(out / "corpus.jsonl", corpus)

    split_counts = {}
    qid_sets = {}
    for split in ("train", "test"):
        table = pq.read_table(files[split])
        required = {"qid", "question", "cid"}
        if not required.issubset(table.column_names):
            raise ValueError(f"Unexpected YuITC {split} schema: {table.schema}")
        queries, qrels = [], []
        for row in table.select(["qid", "question", "cid"]).to_pylist():
            qid = str(row["qid"])
            query = str(row["question"] or "").strip()
            if not query:
                raise ValueError(f"Empty YuITC question: qid={qid}")
            relevant = list(dict.fromkeys(str(cid) for cid in (row["cid"] or [])))
            absent = set(relevant) - corpus_ids
            if absent:
                raise ValueError(f"YuITC qid={qid} has {len(absent)} cid values absent from corpus")
            queries.append({"qid": qid, "query": query})
            qrels.extend({"qid": qid, "doc_id": cid, "relevance": 1} for cid in relevant)
        qids = [row["qid"] for row in queries]
        if len(qids) != len(set(qids)):
            raise ValueError(f"Duplicate YuITC qid values in {split}")
        dump_jsonl(out / f"queries_{split}.jsonl", queries)
        dump_jsonl(out / f"qrels_{split}.jsonl", qrels)
        split_counts[split] = {"queries": len(queries), "qrels": len(qrels)}
        qid_sets[split] = set(qids)
    overlap = qid_sets["train"] & qid_sets["test"]
    if overlap:
        raise ValueError(f"YuITC train/test qid overlap: {len(overlap)}")

    generated = [out / name for name in ("corpus.jsonl", "queries_train.jsonl", "qrels_train.jsonl",
                                          "queries_test.jsonl", "qrels_test.jsonl")]
    manifest = {
        "dataset": repo, "revision": revision, "task": "information_retrieval",
        "license": "mit", "schema": {"corpus": ["doc_id", "text"],
        "queries": ["qid", "query"], "qrels": ["qid", "doc_id", "relevance"]},
        "metric_protocol": ["recall@10", "recall@50", "mrr", "map", "ndcg@10"],
        "split_policy": (
            "Use train for development only. Keep official test qrels untouched until the Zalo "
            "pipeline and configurations are frozen; then use YuITC test for external confirmation."
        ),
        "counts": {"corpus_documents": len(corpus), **split_counts,
                   "train_test_qid_overlap": len(overlap)},
        "raw_files": {name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
                      for name, path in files.items()},
        "processed_files": {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
                            for path in generated},
    }
    dump_json(out / "manifest.json", manifest)
    return manifest


def add_qa(revision: str, raw_root: Path, output_root: Path) -> dict:
    repo = SOURCES["kiethuynhanh"]
    raw = raw_root / "kiethuynhanh"
    out = output_root / "kiethuynhanh"
    path = download(repo, revision, "data/train-00000-of-00001.parquet", raw)
    table = pq.read_table(path)
    required = {"field", "question", "context", "answer", "created_at"}
    if not required.issubset(table.column_names):
        raise ValueError(f"Unexpected QA dataset schema: {table.schema}")
    rows = []
    for row in table.select(sorted(required)).to_pylist():
        rows.append({key: str(row[key] or "") for key in sorted(required)})
    dump_jsonl(out / "qa.jsonl", rows)
    processed = out / "qa.jsonl"
    manifest = {
        "dataset": repo, "revision": revision, "task": "extractive_question_answering",
        "license": "mit", "columns": sorted(required), "examples": len(rows),
        "raw_file": {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)},
        "processed_file": {"path": str(processed.relative_to(ROOT)),
                           "sha256": sha256(processed), "bytes": processed.stat().st_size},
        "intended_use": "Auxiliary natural-language demo or downstream QA evaluation only.",
        "retrieval_note": "Not a ranking benchmark; QA rows are not converted to retrieval qrels.",
    }
    dump_json(out / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *SOURCES], default="all")
    args = parser.parse_args()
    api = HfApi()
    selected = list(SOURCES) if args.dataset == "all" else [args.dataset]
    revisions = {key: api.dataset_info(SOURCES[key]).sha for key in selected}
    raw_root = ROOT / "data/raw/public_datasets"
    output_root = ROOT / "data/processed/public"
    results = {}
    for key in selected:
        if key == "yuitc":
            results[key] = add_yuitc(revisions[key], raw_root, output_root)
        else:
            results[key] = add_qa(revisions[key], raw_root, output_root)
    print(json.dumps({key: value["counts"] if "counts" in value else {"examples": value["examples"]}
                      for key, value in results.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
