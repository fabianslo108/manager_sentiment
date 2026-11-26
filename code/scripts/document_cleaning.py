"""Clean Bill McDonald 10-K / 10-Q text and apply the sample screens.

``raw_data`` keeps the file exactly as published. ``input_data`` receives the
cleaned text, one filing per accession number, under
``{year}/{month}/{form}/``.

Screens, applied in this order:

* one row per accession number
* first 10-K for the firm in the calendar year (every 10-Q is kept)
* at least 180 days between a firm's successive 10-K filings
* 10-K cleaned word count at least 2,000
* drop finance (Fama-French 11) and utilities (Fama-French 8)
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pandas as pd

from reports import parse_report_filename
from utils import REPO_ROOT, get_logger

logger = get_logger(__name__)

RAW_DATA_DIR = REPO_ROOT / "raw_data"
SIC_CODES_PATH = Path(__file__).resolve().parent / "siccodes12.txt"
MIN_10K_WORDS = 2_000
MIN_10K_GAP_DAYS = 180
EXCLUDED_FF12 = {"8", "11"}  # Utils, Money

_RANGE_RE = re.compile(r"(\d{4})\s*-\s*(\d{4})")
_SECTION_RE = re.compile(r"^\s*(\d{1,2})\s+([A-Za-z]+)\b")
_SIC_RE = re.compile(
    r"STANDARD INDUSTRIAL CLASSIFICATION:.*?\[(\d{4})\]",
    re.IGNORECASE | re.DOTALL,
)
_TAG_RE = re.compile(r"</?[A-Za-z][^>\n]*>")
_EXHIBIT_RE = re.compile(r"<EX-[^>]*>.*?</EX-[^>]*>", re.IGNORECASE | re.DOTALL)
_BASE64_RE = re.compile(r"(?:data:image/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{40,})|(?:[A-Za-z0-9+/]{80,}={0,2})")
_NON_TEXT_RE = re.compile(r"[^\x09\x0a\x0d\x20-\x7e]")
_SPACE_RE = re.compile(r"[ \t]+")
_BLANK_RE = re.compile(r"\n{3,}")
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

LOG_COLUMNS = (
    "path",
    "CIK",
    "FILING_DATE",
    "ACC_NUM",
    "FORM_TYPE",
    "SIC",
    "ff12",
    "n_words",
    "status",
    "reason",
)


def load_excluded_sic_ranges(path: str | Path = SIC_CODES_PATH) -> list[tuple[int, int, str]]:
    """SIC ranges for the finance and utility groups in ``Siccodes12.txt``."""
    ranges: list[tuple[int, int, str]] = []
    current: str | None = None
    for line in Path(path).read_text().splitlines():
        section = _SECTION_RE.match(line)
        if section and not _RANGE_RE.search(line):
            current = section.group(1) if section.group(1) in EXCLUDED_FF12 else None
            continue
        if current is None:
            continue
        found = _RANGE_RE.search(line)
        if found:
            ranges.append((int(found.group(1)), int(found.group(2)), current))
    if not ranges:
        raise ValueError(f"no finance/utility SIC ranges found in {path}")
    return ranges


def sic_sector(sic: object, ranges: list[tuple[int, int, str]]) -> str | None:
    """``"8"`` utilities or ``"11"`` finance when ``sic`` falls in an excluded range."""
    if sic is None or (isinstance(sic, float) and pd.isna(sic)):
        return None
    text = str(sic).strip()
    if not text or text.lower() == "nan":
        return None
    code = int(float(text))
    for low, high, group in ranges:
        if low <= code <= high:
            return group
    return None


def parse_sic(text: str) -> str | None:
    """SIC code from the McDonald header, when the header is still present."""
    head = text[:8000]
    match = _SIC_RE.search(head)
    return match.group(1) if match else None


def clean_filing_text(text: str) -> str:
    """Drop the header, exhibits, markup, encoded images and non-text bytes."""
    body = re.sub(r"<Header>.*?</Header>", " ", text, count=1, flags=re.DOTALL | re.IGNORECASE)
    body = _EXHIBIT_RE.sub(" ", body)
    body = re.sub(r"<DOCUMENT>.*?</DOCUMENT>", " ", body, flags=re.DOTALL | re.IGNORECASE)
    body = _BASE64_RE.sub(" ", body)
    body = _TAG_RE.sub(" ", body)
    body = _NON_TEXT_RE.sub(" ", body)
    body = _SPACE_RE.sub(" ", body)
    body = _BLANK_RE.sub("\n\n", body)
    return body.strip()


def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def inventory_filings(root: str | Path) -> pd.DataFrame:
    """Every whole 10-K and 10-Q under ``root``. Amendments do not match the name pattern."""
    root = Path(root)
    rows: list[dict] = []
    for path in sorted(root.rglob("*.txt")):
        parsed = parse_report_filename(path.name)
        if parsed is None or parsed.get("SECTION"):
            continue
        rows.append({**parsed, "path": str(path)})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["FILING_DATE", "FORM_TYPE", "CIK", "ACC_NUM", "SECTION", "path"])
    frame["FILING_DATE"] = frame["FILING_DATE"].astype(str)
    frame["CIK"] = frame["CIK"].astype(str).str.lstrip("0").replace({"": "0"})
    frame["year"] = frame["FILING_DATE"].str[:4]
    return frame


def _empty_log() -> pd.DataFrame:
    return pd.DataFrame(columns=list(LOG_COLUMNS))


def screen_filings(
    filings: pd.DataFrame,
    ranges: list[tuple[int, int, str]],
    word_counts: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(kept, log)``. ``word_counts`` is indexed like ``filings``."""
    if filings.empty:
        return filings.copy(), _empty_log()

    work = filings.copy()
    work["_row"] = range(len(work))
    work["_words"] = pd.NA if word_counts is None else pd.Series(word_counts).to_numpy()
    if "SIC" not in work.columns:
        work["SIC"] = pd.NA
    work["ff12"] = work["SIC"].map(lambda sic: sic_sector(sic, ranges))

    reason = pd.Series(pd.NA, index=work.index, dtype="object")

    duplicate = work["ACC_NUM"].duplicated(keep="first")
    reason = reason.mask(duplicate.to_numpy(), "duplicate_acc_num")

    ordered = work.sort_values(["CIK", "FORM_TYPE", "FILING_DATE", "ACC_NUM"])
    tenk_rows = ordered["FORM_TYPE"].eq("10-K")
    later_10k = pd.Series(False, index=ordered.index)
    later_10k.loc[tenk_rows] = ordered.loc[tenk_rows].duplicated(["CIK", "year"], keep="first").to_numpy()
    reason.loc[later_10k] = reason.loc[later_10k].fillna("not_first_10k_in_year")

    tenk = ordered[(ordered["FORM_TYPE"] == "10-K") & reason.loc[ordered.index].isna()].copy()
    previous: dict[str, pd.Timestamp] = {}
    too_close: list = []
    for idx, row in tenk.iterrows():
        filed = pd.to_datetime(row["FILING_DATE"], format="%Y%m%d")
        prior = previous.get(row["CIK"])
        if prior is not None and (filed - prior).days < MIN_10K_GAP_DAYS:
            too_close.append(idx)
            continue
        previous[row["CIK"]] = filed
    if too_close:
        reason.loc[too_close] = "within_180_days_of_prior_10k"

    if word_counts is not None:
        short = (work["FORM_TYPE"] == "10-K") & (work["_words"].isna() | (work["_words"] < MIN_10K_WORDS))
        reason = reason.mask(reason.isna() & short, "fewer_than_2000_words")

    excluded = work["ff12"].notna()
    reason = reason.mask(reason.isna() & excluded, "financial_or_utility")

    log = pd.DataFrame(
        {
            "path": work["path"],
            "CIK": work["CIK"],
            "FILING_DATE": work["FILING_DATE"],
            "ACC_NUM": work["ACC_NUM"],
            "FORM_TYPE": work["FORM_TYPE"],
            "SIC": work["SIC"],
            "ff12": work["ff12"],
            "n_words": work["_words"],
            "status": reason.isna().map({True: "kept", False: "dropped"}),
            "reason": reason.fillna("kept"),
        }
    )
    kept = work.loc[reason.isna()].drop(columns=["_row"]).reset_index(drop=True)
    return kept, log.reset_index(drop=True)


def output_path(input_root: Path, filing_date: str, form_type: str, filename: str) -> Path:
    """``input_data/{year}/{month}/{form}/{filename}``."""
    return input_root / filing_date[:4] / filing_date[4:6] / form_type / filename


def write_cleaned_copy(source: Path, destination: Path) -> tuple[str, int]:
    """Clean one raw filing and return ``(text, word_count)``."""
    text = clean_filing_text(source.read_text(errors="replace"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text + "\n")
    return text, count_words(text)


def summarize_log(log: pd.DataFrame) -> pd.DataFrame:
    """One row per reason, with the filing count."""
    if log.empty:
        return pd.DataFrame(columns=["reason", "n"])
    summary = log.groupby(["status", "reason"], dropna=False).size().rename("n").reset_index()
    return summary.sort_values(["status", "n"], ascending=[True, False]).reset_index(drop=True)


def save_log(log: pd.DataFrame, log_dir: str | Path) -> tuple[Path, Path]:
    """Write the row-level log and the reason summary."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    detail = log_dir / "cleaning_log.csv"
    summary_path = log_dir / "cleaning_summary.csv"
    log.to_csv(detail, index=False)
    summarize_log(log).to_csv(summary_path, index=False)
    logger.info("wrote cleaning log to %s", detail)
    return detail, summary_path


def attach_sic_from_headers(filings: pd.DataFrame) -> pd.DataFrame:
    """Fill a missing SIC from the first 8KB of each raw file."""
    out = filings.copy()
    if "SIC" not in out.columns:
        out["SIC"] = pd.NA
    missing = out["SIC"].isna()
    for idx in out.index[missing]:
        head = Path(out.at[idx, "path"]).read_text(errors="replace")[:8000]
        out.at[idx, "SIC"] = parse_sic(head)
    return out


def clean_raw_directory(
    raw_root: str | Path,
    input_root: str | Path,
    log_dir: str | Path,
    sic_path: str | Path = SIC_CODES_PATH,
) -> pd.DataFrame:
    """Screen ``raw_root`` and write the filings that pass into ``input_root``.

    Word counts used for the 2,000-word screen are counted on the cleaned text.
    """
    raw_root = Path(raw_root)
    input_root = Path(input_root)
    filings = inventory_filings(raw_root)
    if filings.empty:
        log = _empty_log()
        save_log(log, log_dir)
        logger.warning("no filings under %s", raw_root)
        return log

    filings = attach_sic_from_headers(filings)
    ranges = load_excluded_sic_ranges(sic_path)
    # Word count needs the cleaned body. Clean into a temp name only after the
    # metadata screens, so a dropped finance filing is not written out.
    meta, log = screen_filings(filings, ranges, word_counts=None)
    # The word screen was skipped above because counts were unknown. Apply it
    # while writing, and correct the log for 10-Ks that come out too short.
    log = log.set_index("path", drop=False)
    written = 0
    for row in meta.itertuples(index=False):
        destination = output_path(input_root, row.FILING_DATE, row.FORM_TYPE, Path(row.path).name)
        _text, n_words = write_cleaned_copy(Path(row.path), destination)
        log.loc[row.path, "n_words"] = n_words
        if row.FORM_TYPE == "10-K" and n_words < MIN_10K_WORDS:
            destination.unlink(missing_ok=True)
            log.loc[row.path, "status"] = "dropped"
            log.loc[row.path, "reason"] = "fewer_than_2000_words"
            continue
        written += 1
    log = log.reset_index(drop=True)
    save_log(log, log_dir)
    logger.info("kept %d filing(s) in %s", written, input_root)
    return log


def stage_sample(
    source_root: str | Path,
    raw_root: str | Path,
    lm_summary: str | Path,
    n: int = 100,
    seed: int = 42,
    per_form: int = 50,
) -> pd.DataFrame:
    """Copy ``n`` filings that pass the metadata screens from a McDonald year folder.

    ``source_root`` is the year directory with ``QTR1`` ... ``QTR4``. The copy
    in ``raw_root`` is byte-for-byte. Word count and SIC come from the
    Loughran-McDonald summary so the whole year does not have to be re-read.
    """
    source_root = Path(source_root)
    raw_root = Path(raw_root)
    filings = inventory_filings(source_root)
    years = set(filings["year"].dropna()) if len(filings) else set()
    summary = _load_lm_year(lm_summary, years)
    filings = filings.merge(summary, on=["CIK", "FILING_DATE", "ACC_NUM", "FORM_TYPE"], how="left")
    ranges = load_excluded_sic_ranges()
    # LM N_Words is the published length. Require it up front so the later
    # cleaned-text check is not the only screen, and so short 10-Ks are not copied.
    words = filings["N_Words"] if "N_Words" in filings.columns else None
    kept, log = screen_filings(filings, ranges, word_counts=words)
    if kept.empty:
        raise RuntimeError(f"no filings under {source_root} passed the screens")

    parts = []
    for form, quota in (("10-K", per_form), ("10-Q", n - per_form)):
        pool = kept[kept["FORM_TYPE"] == form]
        take = min(quota, len(pool))
        if take < quota:
            logger.warning("only %d %s filing(s) passed; wanted %d", len(pool), form, quota)
        parts.append(pool.sample(n=take, random_state=seed))
    chosen = pd.concat(parts, ignore_index=True)
    if len(chosen) < n:
        rest = kept[~kept["ACC_NUM"].isin(chosen["ACC_NUM"])]
        extra = min(n - len(chosen), len(rest))
        if extra:
            chosen = pd.concat([chosen, rest.sample(n=extra, random_state=seed)], ignore_index=True)

    raw_root.mkdir(parents=True, exist_ok=True)
    for old in raw_root.rglob("*.txt"):
        old.unlink()
    for row in chosen.itertuples(index=False):
        source = Path(row.path)
        quarter = source.parent.name if source.parent.name.upper().startswith("QTR") else "QTR"
        destination = raw_root / source.parent.parent.name / quarter / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    logger.info("copied %d raw filing(s) to %s", len(chosen), raw_root)
    dropped = log[log["status"] == "dropped"]
    logger.info("screened %d source filing(s); %d dropped before the draw", len(log), len(dropped))
    return chosen


def _load_lm_year(path: str | Path, years: set[str]) -> pd.DataFrame:
    usecols = ["CIK", "FILING_DATE", "ACC_NUM", "FORM_TYPE", "SIC", "N_Words"]
    pieces = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=200_000, dtype=str):
        chunk = chunk[chunk["FILING_DATE"].str[:4].isin(years) & chunk["FORM_TYPE"].isin(["10-K", "10-Q"])]
        if not chunk.empty:
            pieces.append(chunk)
    if not pieces:
        return pd.DataFrame(columns=["CIK", "FILING_DATE", "ACC_NUM", "FORM_TYPE", "SIC", "N_Words"])
    frame = pd.concat(pieces, ignore_index=True)
    frame["CIK"] = frame["CIK"].astype(str).str.replace(r"\.0$", "", regex=True).str.lstrip("0").replace({"": "0"})
    frame["FILING_DATE"] = frame["FILING_DATE"].astype(str).str.slice(0, 8)
    frame["N_Words"] = pd.to_numeric(frame["N_Words"], errors="coerce")
    return frame.drop_duplicates(["CIK", "FILING_DATE", "ACC_NUM", "FORM_TYPE"])
