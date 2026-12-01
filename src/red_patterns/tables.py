"""Run discovery and one-run/one-pair-at-a-time sweep measurements."""

from pathlib import Path

import numpy as np
import pandas as pd

from .dct_dispersion import read_run as read_modal_run
from .finite_time_stability import analyze_adaptive, prepare_pair
from .measurements import MAX_WAVELENGTH_M, compare_fields, pattern_measurements
from .models import run_payload_adapter
from .runs import RunData
from .stability_sweep import match_ridge_entries
from .sweep_catalog import SweepEntry, load_sweep_catalog

READ_ERRORS = (OSError, KeyError, ValueError, IndexError)


def _metadata(spec):
    phi = spec.phi.params.model_dump(mode="json")
    return phi | {
        "model": spec.variant.value,
        "gradient": spec.gradient.value,
        "nu": getattr(spec, "NU", None),
        "mu": getattr(spec, "MU", None),
        "duration_s": spec.T,
        "dt_s": spec.DT,
        "save_interval_s": spec.storeTime,
        "run_spec": spec.model_dump_json(),
    }


def _discover(run_id, path, planned=None):
    path = Path(path)
    row = {
        "run_id": run_id,
        "run_path": str(path.resolve()),
        "available": path.is_file(),
    }
    if planned is not None:
        row.update(_metadata(planned))
    try:
        run = RunData.from_h5(path) if row["available"] else None
        sidecar = path.parent / "run_spec.json"
        spec = None
        if run is not None and run.run_spec:
            spec = run_payload_adapter.validate_json(run.run_spec)
        elif sidecar.is_file():
            spec = run_payload_adapter.validate_json(sidecar.read_bytes())
        if planned is not None and spec is not None and planned != spec:
            raise ValueError("Result specification differs from the sweep definition")
        if spec:
            row.update(_metadata(spec))
        if run is None:
            return row | {"availability": "missing result file"}
        model = run.config.model
        row.update(
            model="taylor" if model.modelType == "TAYL" else "convolution",
            nu=getattr(model.variant, "NU", None),
            mu=getattr(model.variant, "MU", None),
            gradient=model.gradientType.lower().replace("_", "-"),
            stored_fields=",".join(run.fields),
        )
    except READ_ERRORS as exc:
        return row | {"availability": str(exc)}
    return row | {"availability": "ready"}


def _run_table(rows):
    table = pd.DataFrame(rows)
    if table.empty:
        return pd.DataFrame(columns=["run_id", "run_path"])
    if table.run_id.duplicated().any():
        raise ValueError("Each run_id must be unique.")
    return table


def read_local_runs(paths):
    return _run_table([_discover(run_id, path) for run_id, path in paths.items()])


def read_condor_sweep(directory):
    return _run_table(
        [
            _discover(e.run_id, e.run_h5, e.run)
            for e in load_sweep_catalog(directory).entries
        ]
    )


def _records(runs):
    if (
        not {"run_id", "run_path"} <= set(runs.columns)
        or runs.run_id.duplicated().any()
    ):
        raise ValueError("Provide run_path and a unique run_id for each run.")
    for row in runs.to_dict("records"):
        yield row | {"run_path": str(row["run_path"])}


def _open(row):
    if not Path(row["run_path"]).is_file():
        raise FileNotFoundError("missing result file")
    if row.get("availability") not in (None, "ready", "missing result file"):
        raise ValueError(row["availability"])
    return RunData.from_h5(row["run_path"])


def _with_columns(rows, columns):
    table = pd.DataFrame(rows)
    for name in columns:
        if name not in table:
            table[name] = np.nan
    return table


def summarize_patterns(
    runs, *, frame=-1, prominence_fraction=0.1, max_wavelength_m=MAX_WAVELENGTH_M
):
    columns = [
        "run_id",
        "run_path",
        "status",
        "band_count",
        "positions_m",
        "heights",
        "gaps_m",
        "gap_midpoints_m",
        "mean_spacing_m",
        "spacing_std_m",
        "prominence",
        "time_s",
        "dct_dominant_m",
        "dct_centroid_m",
        "fft_dominant_m",
        "fft_centroid_m",
    ]
    for name in ("rbc_volume_per_area", "rbc_mass_per_area"):
        columns.extend([name + "_max_abs_drift", name + "_drift_kind"])
    settings = {
        "frame": frame,
        "prominence_fraction": prominence_fraction,
        "max_wavelength_m": max_wavelength_m,
    }
    rows = []
    for row in _records(runs):
        try:
            result = pattern_measurements(_open(row), **settings)
        except READ_ERRORS as exc:
            result = {"status": str(exc)}
        rows.append(row | settings | result)
    return _with_columns(rows, columns)


def compare_runs(runs, reference_id, *, candidate_ids=None):
    """Compare named candidates, or rank the Taylor runs for a convolution reference."""
    records = [
        row
        if isinstance(row.get("model"), str)
        else _discover(row["run_id"], row["run_path"]) | row
        for row in _records(runs)
    ]
    reference = next((r for r in records if r["run_id"] == reference_id), None)
    if reference is None:
        raise ValueError(f"Unknown reference run {reference_id!r}")
    ids = None if candidate_ids is None else set(candidate_ids)
    if ids is not None and not ids.issubset({r["run_id"] for r in records}):
        raise ValueError("Unknown candidate run ID")
    rows = []
    for row in records:
        if row["run_id"] == reference_id:
            continue
        if ids is not None:
            if row["run_id"] not in ids:
                continue
        elif reference.get("model") == row.get("model") == "convolution":
            continue
        try:
            pair = compare_fields(_open(reference), _open(row))
            result = {k: pair[k] for k in ("rmse", "relative_l2", "relative_l2_status")}
            result["status"] = "ok"
        except READ_ERRORS as exc:
            result = {"status": str(exc)}
        rows.append(
            row
            | {"reference_id": reference_id, "reference_path": reference["run_path"]}
            | result
        )
    table = _with_columns(
        rows, ["run_id", "reference_id", "status", "rmse", "relative_l2"]
    )
    table["rmse_rank"] = table.rmse.rank(method="min")
    return table.sort_values("rmse", kind="stable", ignore_index=True)


def match_ridges(runs):
    entries, unavailable, errors, metadata = [], [], {}, {}
    for row in _records(runs):
        spec_json = row.get("run_spec")
        if not isinstance(spec_json, str):
            row = _discover(row["run_id"], row["run_path"]) | {
                k: v for k, v in row.items() if k != "run_spec"
            }
            spec_json = row.get("run_spec")
        if row.get("availability") not in (None, "ready", "missing result file"):
            errors[row["run_id"]] = row["availability"]
        if not isinstance(spec_json, str):
            unavailable.append(
                {
                    "run_id": row["run_id"],
                    "reference_id": None,
                    "perturbed_path": row["run_path"],
                    "equilibrium_path": None,
                    "status": row.get("availability", "missing run specification"),
                }
            )
            if unavailable[-1]["status"] == "ready":
                unavailable[-1]["status"] = "missing run specification"
            continue
        spec = run_payload_adapter.validate_json(spec_json).model_copy(
            update={"run_id": row["run_id"]}
        )
        metadata[row["run_id"]] = _metadata(spec) | row
        path = Path(row["run_path"])
        entries.append(SweepEntry(spec, path, path.is_file()))
    pairs = [metadata[p["run_id"]] | p for p in match_ridge_entries(entries)]
    for pair in pairs:
        pair["status"] = errors.get(
            pair["run_id"], errors.get(pair["reference_id"], pair["status"])
        )
    return pairs + unavailable


def ridge_growth(
    runs, *, mode_min=1, mode_max=16, min_samples=8, log_tolerance=None, empirical=True
):
    """One row per pair and requested mode, including unavailable measurements."""
    if log_tolerance is None:
        log_tolerance = 0.25 if empirical else 0.05
    if mode_min < 0 or mode_max < mode_min or min_samples < 5 or log_tolerance <= 0:
        raise ValueError(
            "Choose ordered nonnegative modes, at least five samples and positive tolerance."
        )
    rows = []
    for pair in match_ridges(runs):
        info = pair.copy()
        info["pair_status"] = info.pop("status")
        info["seeded_mode_min"] = info.pop("mode_min", None)
        info["seeded_mode_max"] = info.pop("mode_max", None)
        settings = {
            "mode_min": mode_min,
            "mode_max": mode_max,
            "min_fit_samples": min_samples,
            "log_tolerance": log_tolerance,
            "fit_policy": "empirical" if empirical else "strict",
        }
        try:
            if pair["status"] != "ready":
                raise ValueError(pair["status"])
            prepared = prepare_pair(
                read_modal_run(pair["perturbed_path"]),
                read_modal_run(pair["equilibrium_path"]),
                raw_dct=False,
            )
            high = min(mode_max, len(prepared["z"]) - 1)
            modal_rows = []
            summary = {}
            if high >= mode_min:
                result = analyze_adaptive(
                    prepared,
                    mode_min,
                    high,
                    min_samples=min_samples,
                    log_tolerance=log_tolerance,
                    empirical=empirical,
                    retain_fits=False,
                )
                summary = result["summary"]
                modal_rows = result["table"].to_dict("records")
            modal_rows.extend(
                {"mode": m, "status": "mode outside grid"}
                for m in range(max(mode_min, high + 1), mode_max + 1)
            )
        except READ_ERRORS as exc:
            summary = {}
            modal_rows = [
                {"mode": m, "status": str(exc)} for m in range(mode_min, mode_max + 1)
            ]
        rows.extend(info | summary | settings | m for m in modal_rows)
    return _with_columns(
        rows,
        [
            "run_id",
            "reference_id",
            "mode",
            "growth_s_inv",
            "rate_std_s_inv",
            "max_growth_s_inv",
            "fastest_wavelength_cm",
            "fit_start_s",
            "fit_end_s",
            "status",
        ],
    )
