"""Clean, score and check one filing batch on the server.

Reads raw filings from ``/ssd/nvasilyeva/data/10x`` and the local Llama
weights from ``/ssd/nvasilyeva/models/Llama-3.1-8B``. Cleaned texts are written
under ``/ssd/nvasilyeva/data/10x/cleaned_batches``, next to the year folders.

From the repository root::

    CUDA_VISIBLE_DEVICES=0 python code/scripts/run_batch.py --batch-id 0 --strategy growth \\
        --work-dir /ssd/nvasilyeva/data/10x/cleaned_batches

Several batches run one after another on the same GPU. Each batch is checked
before the next one starts, and the run stops if a check fails::

    CUDA_VISIBLE_DEVICES=0 python code/scripts/run_batch.py --batch-id 0 --n-batches 5 --strategy growth \\
        --work-dir /ssd/nvasilyeva/data/10x/cleaned_batches
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from batch_checks import run_batch_check
from document_cleaning import clean_filing_text, count_words, output_path
from filing_batches import BATCH_DIR, build_and_save_from_directory
from utils import (
    REPO_ROOT,
    SENTIMENT_RESULTS_DIR,
    SERVER_DATA_DIR,
    SERVER_MODEL_DIR,
    SERVER_WORK_DIR,
    get_logger,
)

logger = get_logger(__name__)

WORK_DIR = SERVER_WORK_DIR
MIN_10K_WORDS = 2_000


def _check_work_dir(work_dir: Path, data_root: Path) -> None:
    """Keep cleaned texts out of the raw year folders."""
    work = work_dir.resolve()
    data = data_root.resolve()
    if work == data:
        raise ValueError(f"work dir must not be the raw data folder: {data}")
    try:
        relative = work.relative_to(data)
    except ValueError:
        return
    if relative.parts and relative.parts[0].isdigit() and len(relative.parts[0]) == 4:
        raise ValueError(f"work dir must not be inside a raw year folder: {work}")


def _catalog_ready(batch_dir: Path, data_root: Path) -> bool:
    manifest_path = batch_dir / "batch_manifest.json"
    catalog_path = batch_dir / "filing_batches.parquet"
    if not manifest_path.is_file() or not catalog_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text())
    return manifest.get("data_root") == str(data_root) and "path" in pd.read_parquet(catalog_path).columns


def prepare_batch(batch_id: int, batch_dir: Path, work_dir: Path) -> tuple[Path, Path]:
    """Clean one batch into ``work_dir`` and write its cleaning log."""
    kept = pd.read_parquet(batch_dir / "filing_batches.parquet")
    batch = kept[kept["batch_id"].astype(int).eq(batch_id)].copy()
    if batch.empty:
        raise RuntimeError(f"batch {batch_id} is empty")

    input_dir = work_dir / f"batch_{batch_id:03d}" / "input"
    if input_dir.exists():
        shutil.rmtree(input_dir)
    input_dir.mkdir(parents=True)

    rows = []
    for row in batch.itertuples(index=False):
        source = Path(row.path)
        status, reason, n_words = "kept", "kept", pd.NA
        if not source.is_file():
            status, reason = "dropped", "missing_file"
        else:
            text = clean_filing_text(source.read_text(errors="replace"))
            n_words = count_words(text)
            if row.FORM_TYPE == "10-K" and n_words < MIN_10K_WORDS:
                status, reason = "dropped", "fewer_than_2000_words"
            else:
                destination = output_path(input_dir, str(row.FILING_DATE), row.FORM_TYPE, source.name)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(text + "\n")
        rows.append(
            {
                "path": str(source),
                "CIK": str(row.CIK),
                "FILING_DATE": str(row.FILING_DATE),
                "ACC_NUM": str(row.ACC_NUM),
                "FORM_TYPE": row.FORM_TYPE,
                "n_words": n_words,
                "status": status,
                "reason": reason,
            }
        )
    log = pd.DataFrame(rows)
    log_path = work_dir / f"batch_{batch_id:03d}" / "cleaning_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(log_path, index=False)
    logger.info(
        "batch %d: cleaned %d filing(s), dropped %d",
        batch_id,
        int(log["status"].eq("kept").sum()),
        int(log["status"].eq("dropped").sum()),
    )
    return input_dir, log_path


def score_batch(
    batch_id: int,
    strategy: str,
    model_dir: Path,
    input_dir: Path,
    batch_dir: Path,
    output_dir: Path,
) -> Path:
    output_name = f"batch_{batch_id:03d}_{strategy}.csv"
    command = [
        sys.executable,
        str(REPO_ROOT / "code" / "scripts" / "sentiment_extraction.py"),
        "--model-id",
        str(model_dir),
        "--strategy",
        strategy,
        "--backend",
        "causal",
        "--device",
        "cuda",
        "--dtype",
        "bfloat16",
        "--chunk-size-tokens",
        "4096",
        "--chunk-overlap-tokens",
        "240",
        "--docs-per-batch",
        "1",
        "--max-chunks-per-forward",
        "1",
        "--input-dir",
        str(input_dir),
        "--index-path",
        str(batch_dir / f"batch_{batch_id:03d}.csv"),
        "--output-dir",
        str(output_dir),
        "--output-name",
        output_name,
        "--save-every",
        "200",
    ]
    logger.info("scoring batch %d", batch_id)
    subprocess.run(command, check=True)
    return output_dir / output_name


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Clean, score and check filing batches in order.")
    parser.add_argument("--batch-id", type=int, required=True, help="first batch to run")
    parser.add_argument("--n-batches", type=int, default=1, help="how many batches to run, starting at --batch-id")
    parser.add_argument("--strategy", default="growth", choices=["growth", "financial_risk"])
    parser.add_argument("--data-root", type=Path, default=SERVER_DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=SERVER_MODEL_DIR)
    parser.add_argument("--batch-dir", type=Path, default=BATCH_DIR)
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    parser.add_argument("--output-dir", type=Path, default=SENTIMENT_RESULTS_DIR)
    parser.add_argument("--rebuild-catalog", action="store_true")
    parser.add_argument("--catalog-workers", type=int, default=8)
    args = parser.parse_args(argv)

    if not args.data_root.is_dir():
        raise FileNotFoundError(f"data folder not found: {args.data_root}")
    if not (args.model_dir / "config.json").is_file():
        raise FileNotFoundError(f"model folder not found: {args.model_dir}")
    _check_work_dir(args.work_dir, args.data_root)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    if args.n_batches < 1:
        raise ValueError("--n-batches must be at least 1")

    if args.rebuild_catalog or not _catalog_ready(args.batch_dir, args.data_root):
        logger.info("building the filing catalog from %s", args.data_root)
        build_and_save_from_directory(args.data_root, args.batch_dir, workers=args.catalog_workers)

    last_batch = args.batch_id + args.n_batches - 1
    for batch_id in range(args.batch_id, last_batch + 1):
        input_dir, cleaning_log = prepare_batch(batch_id, args.batch_dir, args.work_dir)
        results = score_batch(
            batch_id, args.strategy, args.model_dir, input_dir, args.batch_dir, args.output_dir
        )
        report = run_batch_check(
            args.batch_dir / f"batch_{batch_id:03d}.csv",
            results,
            args.strategy,
            batch_id,
            args.batch_dir / "checks",
            failures_path=results.with_name(results.stem + ".failures.csv"),
            cleaning_log_path=cleaning_log,
        )
        print(report.to_string(index=False))
        if not bool(report["passed"].all()):
            logger.warning("batch %d failed; stopping before the next batch", batch_id)
            raise SystemExit(1)
        logger.info("batch %d passed", batch_id)


if __name__ == "__main__":
    main()
