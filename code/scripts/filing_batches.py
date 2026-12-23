"""Catalog of 10-K and 10-Q filings and random batches that span every year.

The catalog is the Loughran-McDonald 10-X summary, screened with the same
rules as ``document_cleaning``. Batches are a disjoint partition: each filing
is in one batch, and each batch draws from every year and both form types.
Batch size is set so the estimated scoring time stays under one day.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from document_cleaning import (
    clean_filing_text,
    count_words,
    inventory_filings,
    load_excluded_sic_ranges,
    parse_sic,
    screen_filings,
)
from reports import parse_report_filename
from utils import REPO_ROOT, get_logger

logger = get_logger(__name__)

BATCH_DIR = REPO_ROOT / "filing_batches"
START_YEAR = 2003
END_YEAR = 2025
SEED = 42

#: Planning assumptions. ``seconds_per_chunk`` is not a measured GPU time;
#: raise it if a timed batch runs longer than the estimate.
CHUNK_SIZE_TOKENS = 4096
CHUNK_OVERLAP_TOKENS = 240
TOKENS_PER_WORD = 1.3
SECONDS_PER_CHUNK = 4.0
MAX_BATCH_HOURS = 16.0

CATALOG_COLUMNS = (
    "CIK",
    "FILING_DATE",
    "ACC_NUM",
    "FORM_TYPE",
    "SIC",
    "N_Words",
    "N_Unique_Words",
    "year",
    "status",
    "reason",
    "estimated_chunks",
    "batch_id",
)


def estimated_chunks(
    n_words: float,
    chunk_size: int = CHUNK_SIZE_TOKENS,
    overlap: int = CHUNK_OVERLAP_TOKENS,
    tokens_per_word: float = TOKENS_PER_WORD,
) -> int:
    """Chunk count implied by a word count, matching the extraction window."""
    if n_words is None or (isinstance(n_words, float) and math.isnan(n_words)) or n_words <= 0:
        return 1
    tokens = float(n_words) * tokens_per_word
    if tokens <= chunk_size:
        return 1
    step = max(chunk_size - overlap, 1)
    return 1 + math.ceil((tokens - chunk_size) / step)


def _summary_paths(summary_path: str | Path | list | tuple) -> list[Path]:
    if isinstance(summary_path, (str, Path)):
        return [Path(summary_path)]
    return [Path(path) for path in summary_path]


def load_lm_filings(
    summary_path: str | Path | list | tuple,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
) -> pd.DataFrame:
    """10-K and 10-Q rows from one or more Loughran-McDonald summaries, years inclusive."""
    usecols = ["CIK", "FILING_DATE", "ACC_NUM", "FORM_TYPE", "SIC", "N_Words", "N_Unique_Words"]
    pieces: list[pd.DataFrame] = []
    years = {str(year) for year in range(start_year, end_year + 1)}
    for path in _summary_paths(summary_path):
        for chunk in pd.read_csv(path, usecols=usecols, chunksize=200_000, dtype=str):
            chunk = chunk[chunk["FORM_TYPE"].isin(["10-K", "10-Q"]) & chunk["FILING_DATE"].str[:4].isin(years)]
            if not chunk.empty:
                pieces.append(chunk)
    if not pieces:
        return pd.DataFrame(columns=usecols)
    frame = pd.concat(pieces, ignore_index=True)
    frame["CIK"] = (
        frame["CIK"].astype(str).str.replace(r"\.0$", "", regex=True).str.lstrip("0").replace({"": "0"})
    )
    frame["FILING_DATE"] = frame["FILING_DATE"].astype(str).str.slice(0, 8)
    frame["ACC_NUM"] = frame["ACC_NUM"].astype(str)
    frame["SIC"] = frame["SIC"].astype(str).str.replace(r"\.0$", "", regex=True)
    frame["N_Words"] = pd.to_numeric(frame["N_Words"], errors="coerce")
    frame["N_Unique_Words"] = pd.to_numeric(frame["N_Unique_Words"], errors="coerce")
    frame["year"] = frame["FILING_DATE"].str[:4]
    frame["path"] = frame["ACC_NUM"]
    return frame.sort_values(["FILING_DATE", "ACC_NUM", "CIK", "FORM_TYPE"]).reset_index(drop=True)


def build_catalog(
    summary_path: str | Path | list | tuple,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
    sic_path: str | Path | None = None,
) -> pd.DataFrame:
    """Screen the summary and return one row per filing, kept or dropped."""
    filings = load_lm_filings(summary_path, start_year, end_year)
    if filings.empty:
        sources = ", ".join(str(path) for path in _summary_paths(summary_path))
        raise RuntimeError(f"no 10-K or 10-Q filings for {start_year}-{end_year} in {sources}")
    ranges = load_excluded_sic_ranges() if sic_path is None else load_excluded_sic_ranges(sic_path)
    _kept, log = screen_filings(filings, ranges, filings["N_Words"])
    # The screen log follows the input row order, including repeated accession numbers.
    catalog = filings.drop(columns=["path"]).copy()
    catalog["status"] = log["status"].to_numpy()
    catalog["reason"] = log["reason"].to_numpy()
    catalog["estimated_chunks"] = catalog["N_Words"].map(estimated_chunks)
    catalog["batch_id"] = pd.NA
    return catalog.reset_index(drop=True)


def _batch_hours(chunks: pd.Series, seconds_per_chunk: float) -> float:
    return float(chunks.sum()) * seconds_per_chunk / 3600.0


def assign_batches(
    catalog: pd.DataFrame,
    seed: int = SEED,
    seconds_per_chunk: float = SECONDS_PER_CHUNK,
    max_batch_hours: float = MAX_BATCH_HOURS,
) -> tuple[pd.DataFrame, dict]:
    """Assign every kept filing to a batch. Dropped filings keep a missing batch id."""
    if max_batch_hours <= 0 or seconds_per_chunk <= 0:
        raise ValueError("seconds_per_chunk and max_batch_hours must be positive")

    out = catalog.copy()
    out["batch_id"] = pd.NA
    kept = out["status"].eq("kept")
    work = out.loc[kept, ["year", "FORM_TYPE", "estimated_chunks"]].copy()
    if work.empty:
        raise RuntimeError("no filing passed the catalog screens")

    total_hours = _batch_hours(work["estimated_chunks"], seconds_per_chunk)
    n_batches = max(1, math.ceil(total_hours / max_batch_hours))
    # A year with fewer filings than batches cannot put that year in every batch.
    per_year = work.groupby("year").size()
    n_batches = min(n_batches, int(per_year.min()))

    rng = np.random.default_rng(seed)
    assigned = pd.Series(pd.NA, index=work.index, dtype="Int64")
    while True:
        assigned[:] = pd.NA
        for _, stratum in work.groupby(["year", "FORM_TYPE"], sort=True):
            order = stratum.index.to_numpy().copy()
            rng.shuffle(order)
            assigned.loc[order] = np.arange(len(order)) % n_batches
        hours = work.groupby(assigned)["estimated_chunks"].sum() * seconds_per_chunk / 3600.0
        if float(hours.max()) <= max_batch_hours or n_batches >= int(per_year.min()):
            break
        n_batches += 1
        rng = np.random.default_rng(seed)

    out.loc[work.index, "batch_id"] = assigned.astype(int)
    manifest = {
        "seed": seed,
        "n_batches": int(n_batches),
        "n_kept": int(kept.sum()),
        "n_catalog": int(len(out)),
        "seconds_per_chunk": seconds_per_chunk,
        "max_batch_hours": max_batch_hours,
        "chunk_size_tokens": CHUNK_SIZE_TOKENS,
        "chunk_overlap_tokens": CHUNK_OVERLAP_TOKENS,
        "tokens_per_word": TOKENS_PER_WORD,
        "estimated_total_hours": round(total_hours, 2),
        "estimated_batch_hours_max": round(float(hours.max()), 2),
        "years": sorted(work["year"].unique()),
    }
    logger.info(
        "%d batch(es); longest estimated at %.1f hour(s) at %.1f s/chunk",
        n_batches,
        float(hours.max()),
        seconds_per_chunk,
    )
    return out, manifest


def batch_summary(catalog: pd.DataFrame) -> pd.DataFrame:
    """One row per batch: filings, years, forms, estimated chunks."""
    kept = catalog[catalog["status"].eq("kept")].copy()
    kept["batch_id"] = kept["batch_id"].astype(int)
    rows = []
    for batch_id, group in kept.groupby("batch_id"):
        rows.append(
            {
                "batch_id": int(batch_id),
                "n_filings": int(len(group)),
                "n_10k": int(group["FORM_TYPE"].eq("10-K").sum()),
                "n_10q": int(group["FORM_TYPE"].eq("10-Q").sum()),
                "n_years": int(group["year"].nunique()),
                "year_min": group["year"].min(),
                "year_max": group["year"].max(),
                "estimated_chunks": int(group["estimated_chunks"].sum()),
            }
        )
    return pd.DataFrame(rows)


def save_catalog(catalog: pd.DataFrame, manifest: dict, batch_dir: str | Path = BATCH_DIR) -> Path:
    batch_dir = Path(batch_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = batch_dir / "filing_catalog.parquet"
    kept_path = batch_dir / "filing_batches.parquet"
    catalog.to_parquet(catalog_path, index=False)
    kept = catalog[catalog["status"].eq("kept")].copy()
    kept["batch_id"] = kept["batch_id"].astype(int)
    kept.to_parquet(kept_path, index=False)
    batch_summary(catalog).to_csv(batch_dir / "batch_summary.csv", index=False)
    (batch_dir / "batch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for old in batch_dir.glob("batch_[0-9][0-9][0-9].csv"):
        old.unlink()
    for batch_id, group in kept.groupby("batch_id"):
        index = group[["CIK", "FILING_DATE", "ACC_NUM", "FORM_TYPE"]]
        index.to_csv(batch_dir / f"batch_{int(batch_id):03d}.csv", index=False)
    logger.info("wrote catalog and %d batch index file(s) to %s", manifest["n_batches"], batch_dir)
    return catalog_path


#: One process per filing read. Eight workers stay well inside a 30-40 GB RAM budget.
CATALOG_WORKERS = 8


def _read_filing_stats(path: str) -> tuple[str | None, int]:
    """SIC and cleaned word count for one raw filing."""
    text = Path(path).read_text(errors="replace")
    return parse_sic(text), count_words(clean_filing_text(text))


def build_catalog_from_directory(
    data_root: str | Path,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
    sic_path: str | Path | None = None,
    workers: int = CATALOG_WORKERS,
) -> pd.DataFrame:
    """Inventory year/quarter folders and screen them.

    Each file is read once. SIC comes from the header, and the word count is
    taken on the cleaned text, so the catalog does not need the summary file.
    """
    data_root = Path(data_root)
    filings = inventory_filings(data_root)
    if not filings.empty:
        root = data_root.resolve()
        in_year_folder = []
        for path in filings["path"]:
            try:
                relative = Path(path).resolve().relative_to(root)
            except ValueError:
                in_year_folder.append(False)
                continue
            year_name = relative.parts[0] if relative.parts else ""
            in_year_folder.append(year_name.isdigit() and len(year_name) == 4)
        filings = filings.loc[in_year_folder].copy()
    if filings.empty:
        raise RuntimeError(f"no 10-K or 10-Q filings under {data_root}")
    filings = filings[filings["year"].astype(int).between(start_year, end_year)].copy()
    if filings.empty:
        raise RuntimeError(f"no filings for {start_year}-{end_year} under {data_root}")

    if workers < 1:
        raise ValueError("workers must be at least 1")
    sic_values = []
    word_counts = []
    paths = filings["path"].tolist()
    logger.info("reading %d filing(s) with %d worker(s)", len(paths), workers)
    if workers == 1:
        stats = map(_read_filing_stats, paths)
        pool = None
    else:
        # fork keeps the worker importable when the catalog is built from a notebook.
        method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context(method))
        stats = pool.map(_read_filing_stats, paths, chunksize=32)
    try:
        for i, (sic, n_words) in enumerate(stats, start=1):
            sic_values.append(sic)
            word_counts.append(n_words)
            if i % 5000 == 0:
                logger.info("read %d of %d filing(s) under %s", i, len(filings), data_root)
    finally:
        if pool is not None:
            pool.shutdown()
    filings["SIC"] = sic_values
    filings["N_Words"] = word_counts
    filings["N_Unique_Words"] = pd.NA
    filings = filings.sort_values(["FILING_DATE", "ACC_NUM", "CIK", "FORM_TYPE"]).reset_index(drop=True)

    ranges = load_excluded_sic_ranges() if sic_path is None else load_excluded_sic_ranges(sic_path)
    _kept, log = screen_filings(filings, ranges, filings["N_Words"])
    catalog = filings.copy()
    catalog["status"] = log["status"].to_numpy()
    catalog["reason"] = log["reason"].to_numpy()
    catalog["estimated_chunks"] = catalog["N_Words"].map(estimated_chunks)
    catalog["batch_id"] = pd.NA
    return catalog.reset_index(drop=True)


def build_and_save_from_directory(
    data_root: str | Path,
    batch_dir: str | Path = BATCH_DIR,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
    seed: int = SEED,
    seconds_per_chunk: float = SECONDS_PER_CHUNK,
    max_batch_hours: float = MAX_BATCH_HOURS,
    workers: int = CATALOG_WORKERS,
) -> pd.DataFrame:
    catalog = build_catalog_from_directory(data_root, start_year, end_year, workers=workers)
    catalog, manifest = assign_batches(catalog, seed, seconds_per_chunk, max_batch_hours)
    found = sorted(catalog["year"].unique())
    manifest["data_root"] = str(data_root)
    manifest["start_year"] = start_year
    manifest["end_year"] = end_year
    manifest["years_missing"] = [
        str(year) for year in range(start_year, end_year + 1) if str(year) not in set(found)
    ]
    save_catalog(catalog, manifest, batch_dir)
    return catalog


def build_and_save(
    summary_path: str | Path | list | tuple,
    batch_dir: str | Path = BATCH_DIR,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
    seed: int = SEED,
    seconds_per_chunk: float = SECONDS_PER_CHUNK,
    max_batch_hours: float = MAX_BATCH_HOURS,
) -> pd.DataFrame:
    catalog = build_catalog(summary_path, start_year, end_year)
    catalog, manifest = assign_batches(catalog, seed, seconds_per_chunk, max_batch_hours)
    found = sorted(catalog["year"].unique())
    manifest["summary_path"] = [str(path) for path in _summary_paths(summary_path)]
    manifest["start_year"] = start_year
    manifest["end_year"] = end_year
    manifest["years_missing"] = [
        str(year) for year in range(start_year, end_year + 1) if str(year) not in set(found)
    ]
    save_catalog(catalog, manifest, batch_dir)
    return catalog
