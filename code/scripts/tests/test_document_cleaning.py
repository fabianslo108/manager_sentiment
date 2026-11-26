"""Tests for the filing screens and the text cleaner.

Run with plain Python::

    python code/scripts/tests/test_document_cleaning.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import document_cleaning as dc  # noqa: E402


def _row(**overrides) -> dict:
    base = {
        "CIK": "100",
        "FILING_DATE": "20210315",
        "ACC_NUM": "0000000100-21-000001",
        "FORM_TYPE": "10-K",
        "SIC": "3674",
        "year": "2021",
        "path": "/tmp/a.txt",
        "N_Words": 5000,
    }
    base.update(overrides)
    return base


def test_sic_ranges_match_the_fama_french_groups() -> None:
    ranges = dc.load_excluded_sic_ranges()
    assert dc.sic_sector(4931, ranges) == "8"
    assert dc.sic_sector(6020, ranges) == "11"
    assert dc.sic_sector(3674, ranges) is None


def test_cleaner_drops_header_exhibits_and_markup() -> None:
    raw = """<Header>
STANDARD INDUSTRIAL CLASSIFICATION: SEMICONDUCTORS [3674]
</Header>
Item 7. Revenues grew.
<EX-31.1>
AAAABBBBCCCCDDDDEEEEFFFFGGGGHHHHIIIIJJJJKKKKLLLLMMMMNNNNOOOOPPPPQQQQ
</EX-31.1>
<table><tr><td>ignore</td></tr></table>
"""
    cleaned = dc.clean_filing_text(raw)
    assert "Header" not in cleaned
    assert "EX-31" not in cleaned
    assert "<table>" not in cleaned
    assert "Revenues grew" in cleaned
    assert dc.parse_sic(raw) == "3674"


def test_screens_drop_duplicates_repeats_utilities_and_short_10k() -> None:
    ranges = dc.load_excluded_sic_ranges()
    filings = pd.DataFrame(
        [
            _row(),
            _row(ACC_NUM="0000000100-21-000001", path="/tmp/dup.txt"),
            _row(FILING_DATE="20210901", ACC_NUM="0000000100-21-000002", path="/tmp/second.txt"),
            _row(CIK="200", FILING_DATE="20211001", ACC_NUM="0000000200-21-000001", path="/tmp/early.txt", year="2021"),
            _row(CIK="200", FILING_DATE="20220301", ACC_NUM="0000000200-22-000001", path="/tmp/close.txt", year="2022"),
            _row(CIK="300", SIC="4931", ACC_NUM="0000000300-21-000001", path="/tmp/util.txt"),
            _row(CIK="400", N_Words=100, ACC_NUM="0000000400-21-000001", path="/tmp/short.txt"),
            _row(CIK="500", FORM_TYPE="10-Q", FILING_DATE="20210501", ACC_NUM="0000000500-21-000001", path="/tmp/q.txt", N_Words=100),
            _row(CIK="500", FORM_TYPE="10-Q", FILING_DATE="20210801", ACC_NUM="0000000500-21-000002", path="/tmp/q2.txt", N_Words=100),
        ]
    )
    kept, log = dc.screen_filings(filings, ranges, filings["N_Words"])
    reasons = dict(zip(log["path"], log["reason"]))
    assert reasons["/tmp/dup.txt"] == "duplicate_acc_num"
    assert reasons["/tmp/second.txt"] == "not_first_10k_in_year"
    assert reasons["/tmp/close.txt"] == "within_180_days_of_prior_10k"
    assert reasons["/tmp/util.txt"] == "financial_or_utility"
    assert reasons["/tmp/short.txt"] == "fewer_than_2000_words"
    assert reasons["/tmp/q.txt"] == "kept", "a short 10-Q is not subject to the 10-K word floor"
    assert reasons["/tmp/q2.txt"] == "kept", "later 10-Qs in the same year are kept"
    assert set(kept["path"]) == {"/tmp/a.txt", "/tmp/early.txt", "/tmp/q.txt", "/tmp/q2.txt"}


def main() -> None:
    tests = [
        test_sic_ranges_match_the_fama_french_groups,
        test_cleaner_drops_header_exhibits_and_markup,
        test_screens_drop_duplicates_repeats_utilities_and_short_10k,
    ]
    for func in tests:
        func()
        print(f"  [ok] {func.__name__}")
    print(f"\n{len(tests)} test(s) passed.")


if __name__ == "__main__":
    main()
