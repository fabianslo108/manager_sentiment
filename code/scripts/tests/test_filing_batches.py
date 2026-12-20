"""Tests for year-spanning batches and the checks run after a batch.

Run with plain Python::

    python code/scripts/tests/test_filing_batches.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import batch_checks as bc  # noqa: E402
import filing_batches as fb  # noqa: E402


def _catalog() -> pd.DataFrame:
    rows = []
    for year in ("2003", "2004", "2005"):
        for form, n in (("10-K", 6), ("10-Q", 8)):
            for i in range(n):
                rows.append(
                    {
                        "CIK": str(1000 + i),
                        "FILING_DATE": f"{year}0315",
                        "ACC_NUM": f"{year}-{form}-{i}",
                        "FORM_TYPE": form,
                        "SIC": "3674",
                        "N_Words": 4000 + i,
                        "N_Unique_Words": 500,
                        "year": year,
                        "status": "kept",
                        "reason": "kept",
                        "estimated_chunks": 2,
                        "batch_id": pd.NA,
                    }
                )
    rows.append(
        {
            "CIK": "9",
            "FILING_DATE": "20030315",
            "ACC_NUM": "dropped",
            "FORM_TYPE": "10-K",
            "SIC": "6020",
            "N_Words": 4000,
            "N_Unique_Words": 500,
            "year": "2003",
            "status": "dropped",
            "reason": "financial_or_utility",
            "estimated_chunks": 2,
            "batch_id": pd.NA,
        }
    )
    return pd.DataFrame(rows)


def test_batches_are_disjoint_and_cover_every_year() -> None:
    catalog, manifest = fb.assign_batches(_catalog(), seed=42, seconds_per_chunk=4.0, max_batch_hours=0.02)
    kept = catalog[catalog["status"].eq("kept")]
    assert kept["batch_id"].notna().all()
    assert catalog.loc[catalog["status"].eq("dropped"), "batch_id"].isna().all()
    assert kept["ACC_NUM"].is_unique
    assert manifest["n_batches"] >= 2
    for batch_id, group in kept.groupby("batch_id"):
        assert set(group["year"]) == {"2003", "2004", "2005"}
        assert set(group["FORM_TYPE"]) == {"10-K", "10-Q"}
        hours = group["estimated_chunks"].sum() * 4.0 / 3600.0
        assert hours <= 0.02 + 1e-9


def _scores(batch: pd.DataFrame, shift: float = 0.0) -> pd.DataFrame:
    rows = []
    for i, row in enumerate(batch.itertuples(index=False)):
        positive = 0.40 + (i % 5) * 0.02 + shift
        negative = 0.20
        rows.append(
            {
                "CIK": row.CIK,
                "FILING_DATE": row.FILING_DATE,
                "ACC_NUM": row.ACC_NUM,
                "FORM_TYPE": row.FORM_TYPE,
                "strategy": "growth",
                "positive": positive,
                "negative": negative,
                "polarity": positive - negative,
            }
        )
    return pd.DataFrame(rows)


def test_low_success_rate_fails_and_a_shifted_mean_fails_against_the_reference() -> None:
    catalog, _manifest = fb.assign_batches(_catalog(), seed=1, seconds_per_chunk=3600, max_batch_hours=100)
    batch = catalog[catalog["batch_id"].eq(0)].copy()
    good = _scores(batch)
    report, moments, passed = bc.check_batch(batch, good, "growth")
    assert passed, report.loc[~report["passed"], "detail"].tolist()

    short = good.iloc[: max(1, len(good) // 2)]
    report, _moments, passed = bc.check_batch(batch, short, "growth")
    assert not passed
    assert not bool(report.loc[report["check"].eq("success_rate"), "passed"].iloc[0])

    reference = bc.accept_batch({}, "growth", moments, 0)
    shifted = _scores(batch, shift=0.25)
    report, _moments, passed = bc.check_batch(batch, shifted, "growth", reference=reference)
    assert not passed
    assert not bool(report.loc[report["check"].eq("mean_polarity"), "passed"].iloc[0])


def main() -> None:
    tests = [
        test_batches_are_disjoint_and_cover_every_year,
        test_low_success_rate_fails_and_a_shifted_mean_fails_against_the_reference,
    ]
    for func in tests:
        func()
        print(f"  [ok] {func.__name__}")
    print(f"\n{len(tests)} test(s) passed.")


if __name__ == "__main__":
    main()
