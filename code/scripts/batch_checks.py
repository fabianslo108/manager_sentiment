"""Checks to run as soon as one filing batch has been scored.

The first accepted batch records the score distribution. Later batches are
compared with that reference, so a mean that is far from the batches already
seen fails immediately.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from utils import DOC_KEY_COLUMNS, get_logger

logger = get_logger(__name__)

MIN_SUCCESS_RATE = 0.95
MAX_MEAN_SHIFT = 0.10
MIN_STD_RATIO = 0.5
MAX_STD_RATIO = 2.0
SCORE_COLUMNS = ("positive", "negative", "polarity")


def _keys(frame: pd.DataFrame) -> pd.Series:
    return frame[list(DOC_KEY_COLUMNS)].astype(str).agg("|".join, axis=1)


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype={"CIK": str, "FILING_DATE": str, "ACC_NUM": str, "FORM_TYPE": str})


def score_moments(scores: pd.DataFrame) -> dict:
    """Count, mean and sample standard deviation of the score columns."""
    moments: dict = {"n": int(len(scores))}
    for column in SCORE_COLUMNS:
        values = pd.to_numeric(scores[column], errors="coerce").dropna()
        moments[column] = {
            "n": int(len(values)),
            "mean": None if values.empty else float(values.mean()),
            "std": None if len(values) < 2 else float(values.std(ddof=1)),
        }
    if "FORM_TYPE" in scores.columns:
        by_form = {}
        for form, group in scores.groupby(scores["FORM_TYPE"].astype(str)):
            by_form[str(form)] = score_moments(group.drop(columns=["FORM_TYPE"]))
        if by_form:
            moments["by_form"] = by_form
    return moments


def _combine(left: dict, right: dict) -> dict:
    """Pool two moment dictionaries with a parallel variance update."""
    if not left:
        return right
    n1, n2 = left["n"], right["n"]
    pooled = {"n": n1 + n2}
    for column in SCORE_COLUMNS:
        a, b = left[column], right[column]
        if a["mean"] is None:
            pooled[column] = b
            continue
        if b["mean"] is None:
            pooled[column] = a
            continue
        n = a["n"] + b["n"]
        mean = (a["mean"] * a["n"] + b["mean"] * b["n"]) / n
        var_a = 0.0 if a["std"] is None else a["std"] ** 2
        var_b = 0.0 if b["std"] is None else b["std"] ** 2
        # Sample variances, then the pooled sample variance.
        ss = var_a * max(a["n"] - 1, 0) + var_b * max(b["n"] - 1, 0)
        ss += a["n"] * (a["mean"] - mean) ** 2 + b["n"] * (b["mean"] - mean) ** 2
        std = None if n < 2 else float(np.sqrt(ss / (n - 1)))
        pooled[column] = {"n": n, "mean": float(mean), "std": std}
    forms = set(left.get("by_form", {})) | set(right.get("by_form", {}))
    if forms:
        pooled["by_form"] = {
            form: _combine(left.get("by_form", {}).get(form, {}), right.get("by_form", {}).get(form, {}))
            for form in sorted(forms)
        }
    return pooled


def load_reference(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _check(name: str, passed: bool, detail: str) -> dict:
    return {"check": name, "passed": bool(passed), "detail": detail}


def check_batch(
    batch: pd.DataFrame,
    results: pd.DataFrame,
    strategy: str,
    failures: pd.DataFrame | None = None,
    cleaning_log: pd.DataFrame | None = None,
    reference: dict | None = None,
    min_success_rate: float = MIN_SUCCESS_RATE,
) -> tuple[pd.DataFrame, dict, bool]:
    """Return ``(checks, moments, passed)`` for one scored batch.

    ``batch`` is the batch index. Filings dropped in ``cleaning_log`` are left
    out of the success-rate denominator. ``reference`` is the pooled moments of
    previously accepted batches for this strategy; ``None`` or empty skips the
    distribution comparison and only records the moments.
    """
    batch = batch.copy()
    for column in DOC_KEY_COLUMNS:
        batch[column] = batch[column].astype(str)
    expected = batch
    if cleaning_log is not None and not cleaning_log.empty:
        log = cleaning_log.copy()
        for column in DOC_KEY_COLUMNS:
            if column in log.columns:
                log[column] = log[column].astype(str)
        if "FORM_TYPE" not in log.columns and "REPORT_TYPE" in log.columns:
            log["FORM_TYPE"] = log["REPORT_TYPE"]
        dropped = set(_keys(log[log["status"].eq("dropped")])) if "status" in log.columns else set()
        expected = batch[~_keys(batch).isin(dropped)].copy()

    scored = results.copy()
    if "strategy" in scored.columns:
        scored = scored[scored["strategy"].astype(str).eq(strategy)]
    for column in DOC_KEY_COLUMNS:
        scored[column] = scored[column].astype(str)
    scored["polarity"] = pd.to_numeric(scored.get("polarity"), errors="coerce")
    scored["positive"] = pd.to_numeric(scored.get("positive"), errors="coerce")
    scored["negative"] = pd.to_numeric(scored.get("negative"), errors="coerce")
    ok = scored[np.isfinite(scored["polarity"])].drop_duplicates(list(DOC_KEY_COLUMNS), keep="last")

    expected_keys = set(_keys(expected))
    ok_keys = set(_keys(ok))
    n_expected = len(expected_keys)
    n_ok = len(expected_keys & ok_keys)
    success_rate = 0.0 if n_expected == 0 else n_ok / n_expected

    checks = [
        _check(
            "success_rate",
            success_rate >= min_success_rate and n_expected > 0,
            f"{n_ok} of {n_expected} filings scored ({success_rate:.1%}); minimum {min_success_rate:.0%}",
        )
    ]

    matched = ok[_keys(ok).isin(expected_keys)].copy()
    in_unit = matched["positive"].between(0, 1) & matched["negative"].between(0, 1)
    polarity_gap = (matched["polarity"] - (matched["positive"] - matched["negative"])).abs()
    scores_ok = bool(len(matched)) and bool(in_unit.all()) and bool((polarity_gap <= 1e-6).all())
    checks.append(
        _check(
            "score_range",
            scores_ok,
            "positive and negative are within [0, 1] and polarity equals their difference"
            if scores_ok
            else "a scored filing has a positive or negative outside [0, 1], or a polarity that is not positive minus negative",
        )
    )

    years_expected = set(expected["FILING_DATE"].str[:4])
    years_scored = set(matched["FILING_DATE"].str[:4])
    missing_years = sorted(years_expected - years_scored)
    checks.append(
        _check(
            "year_coverage",
            not missing_years,
            "every batch year has a scored filing"
            if not missing_years
            else "no scored filing in " + ", ".join(missing_years),
        )
    )

    forms_expected = set(expected["FORM_TYPE"])
    forms_scored = set(matched["FORM_TYPE"])
    missing_forms = sorted(forms_expected - forms_scored)
    checks.append(
        _check(
            "form_coverage",
            not missing_forms,
            "every form type in the batch has a scored filing"
            if not missing_forms
            else "no scored filing for " + ", ".join(missing_forms),
        )
    )

    polarity = matched["polarity"].dropna()
    spread_ok = len(polarity) >= 2 and float(polarity.std(ddof=1)) > 0
    checks.append(
        _check(
            "score_spread",
            spread_ok,
            "polarity varies across the batch"
            if spread_ok
            else "polarity does not vary across the scored filings",
        )
    )

    if failures is not None and not failures.empty:
        checks.append(
            _check(
                "failures_recorded",
                True,
                f"{len(failures)} failure row(s) recorded",
            )
        )

    moments = score_moments(matched) if len(matched) else {"n": 0}
    reference = reference or {}
    stored = reference.get(strategy, reference)
    ref = stored.get("moments", stored) if isinstance(stored, dict) else {}
    if ref and ref.get("polarity", {}).get("mean") is not None and moments.get("polarity", {}).get("mean") is not None:
        shift = abs(moments["polarity"]["mean"] - ref["polarity"]["mean"])
        checks.append(
            _check(
                "mean_polarity",
                shift <= MAX_MEAN_SHIFT,
                f"batch mean {moments['polarity']['mean']:.4f}, reference mean {ref['polarity']['mean']:.4f}, "
                f"shift {shift:.4f}, limit {MAX_MEAN_SHIFT:.2f}",
            )
        )
        batch_std = moments["polarity"]["std"]
        ref_std = ref["polarity"]["std"]
        if batch_std and ref_std:
            ratio = batch_std / ref_std
            checks.append(
                _check(
                    "std_polarity",
                    MIN_STD_RATIO <= ratio <= MAX_STD_RATIO,
                    f"batch std {batch_std:.4f}, reference std {ref_std:.4f}, ratio {ratio:.2f}",
                )
            )
        for form, form_moments in moments.get("by_form", {}).items():
            ref_form = ref.get("by_form", {}).get(form)
            if not ref_form or form_moments.get("polarity", {}).get("mean") is None:
                continue
            form_shift = abs(form_moments["polarity"]["mean"] - ref_form["polarity"]["mean"])
            checks.append(
                _check(
                    f"mean_polarity_{form}",
                    form_shift <= MAX_MEAN_SHIFT,
                    f"{form} batch mean {form_moments['polarity']['mean']:.4f}, "
                    f"reference mean {ref_form['polarity']['mean']:.4f}, shift {form_shift:.4f}",
                )
            )
    else:
        checks.append(
            _check(
                "distribution_reference",
                True,
                "no reference yet; this batch's moments are recorded if the other checks pass",
            )
        )

    report = pd.DataFrame(checks)
    passed = bool(report["passed"].all())
    return report, moments, passed


def accept_batch(
    reference: dict,
    strategy: str,
    moments: dict,
    batch_id: int,
) -> dict:
    """Add an accepted batch to the pooled reference."""
    updated = dict(reference)
    previous = updated.get(strategy, {})
    pooled = _combine(previous.get("moments", {}), moments)
    batches = list(previous.get("batches", []))
    if batch_id not in batches:
        batches.append(batch_id)
    updated[strategy] = {"batches": batches, "moments": pooled}
    return updated


def run_batch_check(
    batch_path: str | Path,
    results_path: str | Path,
    strategy: str,
    batch_id: int,
    output_dir: str | Path,
    failures_path: str | Path | None = None,
    cleaning_log_path: str | Path | None = None,
    reference_path: str | Path | None = None,
) -> pd.DataFrame:
    """Check one batch, write the report, and update the reference if it passed."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_path = Path(reference_path) if reference_path else output_dir / "distribution_reference.json"
    batch = _read_table(batch_path)
    results = _read_table(results_path)
    failures = _read_table(failures_path) if failures_path and Path(failures_path).exists() else None
    cleaning_log = _read_table(cleaning_log_path) if cleaning_log_path and Path(cleaning_log_path).exists() else None
    reference = load_reference(reference_path)
    report, moments, passed = check_batch(
        batch, results, strategy, failures=failures, cleaning_log=cleaning_log, reference=reference
    )
    report_path = output_dir / f"batch_{batch_id:03d}_{strategy}_checks.csv"
    report.to_csv(report_path, index=False)
    (output_dir / f"batch_{batch_id:03d}_{strategy}_moments.json").write_text(json.dumps(moments, indent=2) + "\n")
    if passed:
        reference_path.write_text(json.dumps(accept_batch(reference, strategy, moments, batch_id), indent=2) + "\n")
        logger.info("batch %d passed; reference updated", batch_id)
    else:
        failed = report.loc[~report["passed"], "check"].tolist()
        logger.warning("batch %d failed: %s", batch_id, ", ".join(failed))
    return report


def main(argv: list[str] | None = None) -> None:
    import argparse

    from filing_batches import BATCH_DIR

    parser = argparse.ArgumentParser(description="Check one scored filing batch.")
    parser.add_argument("--batch-id", type=int, required=True)
    parser.add_argument("--strategy", default="growth")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--batch-dir", type=Path, default=BATCH_DIR)
    parser.add_argument("--failures", type=Path, default=None)
    parser.add_argument("--cleaning-log", type=Path, default=None)
    args = parser.parse_args(argv)
    report = run_batch_check(
        args.batch_dir / f"batch_{args.batch_id:03d}.csv",
        args.results,
        args.strategy,
        args.batch_id,
        args.batch_dir / "checks",
        failures_path=args.failures,
        cleaning_log_path=args.cleaning_log,
    )
    print(report.to_string(index=False))
    if not bool(report["passed"].all()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
