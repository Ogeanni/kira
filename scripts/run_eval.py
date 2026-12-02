"""
scripts/run_eval.py

One command to reproduce KIRA's retrieval evaluation from a clean clone.

    python scripts/run_eval.py

What it does, in order:
    1. Prepares data if missing (synthetic docs -> chunks). Both steps are
       deterministic (random.seed(42)), so chunk IDs match the audited
       ground truth in data/eval_set_38_audited.json.
    2. 38-query benchmark, configs A / D1 / D2 (scripts/eval_38_query_experiment.py).
    3. Embeds + ingests into the local ChromaDB store, then runs the Ragas
       live eval (scripts/eval_retrieval.py).

Needs OPENAI_API_KEY (embeddings, answer generation, Ragas judge) and
internet access to download the cross-encoder reranker from HuggingFace.
Pinecone is NOT needed: the default backend is local ChromaDB.

Outputs (default: results/eval/):
    benchmark_per_query.csv    one row per (config, query)
    benchmark_summary.csv      one row per (config, metric group, metric)
    benchmark_full.json        everything the benchmark script produces
    ragas_scores.json          aggregate Ragas scores + thresholds + gate result
    ragas_per_question.csv     per-question Ragas scores
    run_info.json              timestamp, models, package versions, steps run

Flags:
    --skip-benchmark   only the Ragas part
    --skip-ragas       only the benchmark
    --out-dir PATH     where to write results
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")


def run_script(*args: str) -> None:
    """Runs a repo script with the current interpreter from the repo root."""
    cmd = [sys.executable, *args]
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=ROOT, check=True)


def prepare_data() -> list[str]:
    """Generates raw docs and chunks if they are not already present."""
    done = []
    if not (ROOT / "data" / "raw" / "metadata_index.json").exists():
        run_script("scripts/generate_data.py")
        done.append("generate_data")
    if not (ROOT / "data" / "chunks" / "sentence_window.json").exists():
        run_script("ingestion/chunker.py")
        done.append("chunker")
    return done


def write_benchmark_files(results: dict, out_dir: Path) -> None:
    """Flattens the benchmark results into CSVs a reviewer can open."""
    per_query_rows = []
    for cfg, r in results.items():
        for q in r["per_query"]:
            per_query_rows.append({"config": cfg, **q})
    with open(out_dir / "benchmark_per_query.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_query_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_query_rows)

    with open(out_dir / "benchmark_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config", "group", "metric", "value"])
        for cfg, r in results.items():
            for group, metrics in r["metrics"].items():
                for metric, value in metrics.items():
                    writer.writerow([cfg, group, metric, round(value, 4)])


def package_versions() -> dict:
    from importlib import metadata

    names = ["openai", "ragas", "datasets", "sentence-transformers", "torch",
             "chromadb", "numpy", "pyarrow"]
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run KIRA's retrieval evaluation")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "eval"))
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not set. Put it in .env or export it, "
              "then re-run. (See .env.example.)", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = prepare_data()
    exit_code = 0

    if not args.skip_benchmark:
        from scripts.eval_38_query_experiment import main as run_benchmark

        results = run_benchmark(results_path=out_dir / "benchmark_full.json")
        write_benchmark_files(results, out_dir)
        steps.append("benchmark")

    if not args.skip_ragas:
        # Ragas evaluates the production retrieval path, which reads from the
        # vector store, so embed + ingest first (both are idempotent).
        from config.settings import get_settings as _gs

        strategy = _gs().chunking_strategy
        run_script("-c", f"from ingestion.embedder import embed_strategy; embed_strategy('{strategy}')")
        run_script("scripts/ingest_docs.py", "--strategy", strategy, "--skip-spot-check")
        from scripts.eval_retrieval import run_eval

        run_eval(out_dir=out_dir, enforce_gate=False)
        steps.append("ragas")
        scores = json.loads((out_dir / "ragas_scores.json").read_text())
        if not scores["gate_passed"]:
            exit_code = 1

    from config.settings import get_settings

    s = get_settings()
    with open(out_dir / "run_info.json", "w") as f:
        json.dump({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "steps_run": steps,
            "embedding_model": s.openai_embedding_model,
            "chat_model": s.openai_chat_model,
            "reranker_model": s.reranker_model,
            "vector_store_backend": s.vector_store_backend,
            "python": sys.version.split()[0],
            "packages": package_versions(),
        }, f, indent=2)

    print(f"\nResults written to {out_dir}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
