#!/usr/bin/env python3
"""Reproduce the descriptor statistics and prepare Supplementary Data 1.

Verified environment
--------------------
Python 3.13.5
NumPy 2.1.3
pandas 2.2.3
SciPy 1.15.3
statsmodels 0.14.4
openpyxl 3.1.5

The bootstrap uses NumPy's PCG64 generator with the fixed default seed
20260908. Change the seed only if all bootstrap confidence intervals in the
manuscript and Supplementary Data 2 are regenerated together.

Example
-------
python reproduce_descriptor_statistics.py input.csv \
  --revised-csv Supplementary_Data_1_Complete_descriptor_matrix_revised.csv \
  --output-xlsx Supplementary_Data_2_reproduced_seed20260908.xlsx
"""

from __future__ import annotations

import argparse
import csv
import platform
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import scipy
import statsmodels
from scipy.stats import pearsonr, rankdata, spearmanr, t
from statsmodels.stats.multitest import multipletests


DEFAULT_SEED = 20260908
DEFAULT_BOOTSTRAP_N = 10_000
RESPONSE = "Cq_avg_0.6"

SPEARMAN_DESCRIPTORS = [
    "delta_q_loss_e",
    "dopant_d_DOS_EF",
    "dopant_d_avg_minus_0.6",
    "dopant_d_avg_plus_0.6",
    "dopant_d_fraction_minus_0.6",
    "dopant_d_fraction_plus_0.6",
    "dopant_d_center_minus_1.2",
    "dopant_d_center_plus_1.2",
    "binding_energy_eV",
    "formation_energy_eV",
    "abs_magnetic_moment_uB",
]

PRIMARY_ELECTRONIC_DESCRIPTORS = [
    "dopant_d_center_minus_1.2",
    "dopant_d_avg_plus_0.6",
    "dopant_d_fraction_plus_0.6",
    "dopant_d_avg_minus_0.6",
    "delta_q_loss_e",
]


def polarity_values(q_minus: float, q_plus: float) -> tuple[float, float]:
    """Return R_Q=|Q_plus|/|Q_minus| and normalized asymmetry A_Q."""
    qn = abs(float(q_minus))
    qp = abs(float(q_plus))
    if qn == 0.0:
        raise ZeroDivisionError("|Q_minus| is zero; polarity ratio is undefined")
    if qn + qp == 0.0:
        raise ZeroDivisionError("|Q_minus|+|Q_plus| is zero; asymmetry is undefined")
    return qp / qn, (qp - qn) / (qp + qn)


def prepare_revised_csv(input_csv: Path, output_csv: Path) -> None:
    """Add explicit polarity-ratio and charge-asymmetry columns.

    All unrelated source fields are copied as strings so their recorded decimal
    precision is preserved. Legacy polarity_0.6 and polarity_1.2 values are
    verified as normalized asymmetries before being renamed.
    """
    with input_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("The input CSV has no header row")
        source_fields = list(reader.fieldnames)
        source_rows = list(reader)

    legacy = {"polarity_0.6", "polarity_1.2"}.issubset(source_fields)
    revised = {
        "polarity_ratio_0.6",
        "charge_asymmetry_0.6",
        "polarity_ratio_1.2",
        "charge_asymmetry_1.2",
    }.issubset(source_fields)
    if not legacy and not revised:
        raise ValueError("Neither legacy nor revised polarity columns were found")

    if legacy:
        output_fields: list[str] = []
        for field in source_fields:
            if field == "polarity_0.6":
                output_fields.extend(
                    ["polarity_ratio_0.6", "charge_asymmetry_0.6"]
                )
            elif field == "polarity_1.2":
                output_fields.extend(
                    ["polarity_ratio_1.2", "charge_asymmetry_1.2"]
                )
            else:
                output_fields.append(field)
    else:
        output_fields = source_fields

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields)
        writer.writeheader()
        for source in source_rows:
            row = dict(source)
            for window in ("0.6", "1.2"):
                ratio, asymmetry = polarity_values(
                    row[f"Q_minus_{window}"], row[f"Q_plus_{window}"]
                )
                if legacy:
                    old_value = float(row[f"polarity_{window}"])
                    if not np.isclose(old_value, asymmetry, rtol=0.0, atol=1e-12):
                        raise ValueError(
                            f"Legacy polarity_{window} is not normalized asymmetry "
                            f"for system {row.get('system', '<unknown>')}"
                        )
                    row[f"polarity_ratio_{window}"] = format(ratio, ".17g")
                    row[f"charge_asymmetry_{window}"] = row[f"polarity_{window}"]
                    del row[f"polarity_{window}"]
                else:
                    if not np.isclose(
                        float(row[f"polarity_ratio_{window}"]),
                        ratio,
                        rtol=0.0,
                        atol=1e-12,
                    ):
                        raise ValueError(f"Invalid polarity ratio for {row['system']}")
                    if not np.isclose(
                        float(row[f"charge_asymmetry_{window}"]),
                        asymmetry,
                        rtol=0.0,
                        atol=1e-12,
                    ):
                        raise ValueError(f"Invalid charge asymmetry for {row['system']}")
            writer.writerow({name: row[name] for name in output_fields})


def validate_dataset(data: pd.DataFrame) -> None:
    required = {
        "stacking",
        "dopant",
        RESPONSE,
        "Q_minus_0.6",
        "Q_plus_0.6",
        "Q_minus_1.2",
        "Q_plus_1.2",
        "polarity_ratio_0.6",
        "charge_asymmetry_0.6",
        "polarity_ratio_1.2",
        "charge_asymmetry_1.2",
        *SPEARMAN_DESCRIPTORS,
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if len(data) != 32:
        raise ValueError(f"Expected 32 systems, found {len(data)}")
    if data[list(required)].isna().any().any():
        raise ValueError("Missing values were found in required columns")
    counts = data.groupby("stacking")["dopant"].nunique().to_dict()
    if counts != {"H2": 16, "R5": 16}:
        raise ValueError(f"Expected 16 dopants per stacking, found {counts}")
    if data.duplicated(["stacking", "dopant"]).any():
        raise ValueError("Duplicate stacking-dopant records were found")

    for window in ("0.6", "1.2"):
        qn = data[f"Q_minus_{window}"].abs()
        qp = data[f"Q_plus_{window}"].abs()
        ratio = qp / qn
        asymmetry = (qp - qn) / (qp + qn)
        if not np.allclose(data[f"polarity_ratio_{window}"], ratio, atol=1e-12):
            raise ValueError(f"polarity_ratio_{window} failed validation")
        if not np.allclose(
            data[f"charge_asymmetry_{window}"], asymmetry, atol=1e-12
        ):
            raise ValueError(f"charge_asymmetry_{window} failed validation")


def bh_adjust(p_values: pd.Series | list[float] | np.ndarray) -> np.ndarray:
    return multipletests(np.asarray(p_values, dtype=float), method="fdr_bh")[1]


def spearman_pair(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    result = spearmanr(x.to_numpy(float), y.to_numpy(float))
    return float(result.statistic), float(result.pvalue)


def partial_spearman(
    x: pd.Series, y: pd.Series, control: pd.Series
) -> tuple[float, float]:
    """Partial Spearman correlation with one control and n-3 df."""
    xr = rankdata(x.to_numpy(float))
    yr = rankdata(y.to_numpy(float))
    zr = rankdata(control.to_numpy(float))
    design = np.column_stack([np.ones(len(zr)), zr])
    x_resid = xr - design @ np.linalg.lstsq(design, xr, rcond=None)[0]
    y_resid = yr - design @ np.linalg.lstsq(design, yr, rcond=None)[0]
    rho = float(pearsonr(x_resid, y_resid).statistic)
    df = len(xr) - 3
    statistic = rho * np.sqrt(df / max(1e-15, 1.0 - rho**2))
    p_value = float(2.0 * t.sf(abs(statistic), df))
    return rho, p_value


def bootstrap_spearman_ci(
    x: pd.Series,
    y: pd.Series,
    rng: np.random.Generator,
    n_resamples: int,
) -> tuple[float, float]:
    x_values = x.to_numpy(float)
    y_values = y.to_numpy(float)
    n = len(x_values)
    values: list[float] = []
    for _ in range(n_resamples):
        indices = rng.integers(0, n, size=n)
        rho = float(spearmanr(x_values[indices], y_values[indices]).statistic)
        if np.isfinite(rho):
            values.append(rho)
    if len(values) < int(0.95 * n_resamples):
        raise RuntimeError("Too many undefined bootstrap correlations")
    low, high = np.percentile(np.asarray(values), [2.5, 97.5])
    return float(low), float(high)


def paired_mean(data: pd.DataFrame) -> pd.DataFrame:
    numeric = data.select_dtypes(include=[np.number]).columns
    paired = data.groupby("dopant", as_index=False)[list(numeric)].mean()
    if len(paired) != 16:
        raise ValueError("Paired-mean analysis did not yield 16 dopants")
    return paired


def build_tables(
    data: pd.DataFrame, seed: int, bootstrap_n: int
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    tables: dict[str, pd.DataFrame] = {}

    spearman_rows = []
    for stacking in ("H2", "R5"):
        subset = data[data["stacking"] == stacking]
        start = len(spearman_rows)
        for descriptor in SPEARMAN_DESCRIPTORS:
            rho, p_value = spearman_pair(subset[RESPONSE], subset[descriptor])
            spearman_rows.append(
                {
                    "stacking": stacking,
                    "descriptor": descriptor,
                    "rho": rho,
                    "p_value": p_value,
                    "n": len(subset),
                }
            )
        p_slice = [row["p_value"] for row in spearman_rows[start:]]
        for row, q_value in zip(spearman_rows[start:], bh_adjust(p_slice)):
            row["q_BH_11_tests"] = float(q_value)
    tables["Spearman_all"] = pd.DataFrame(spearman_rows)

    bootstrap_rows = []
    for stacking in ("H2", "R5"):
        subset = data[data["stacking"] == stacking]
        for descriptor in PRIMARY_ELECTRONIC_DESCRIPTORS:
            rho, _ = spearman_pair(subset[RESPONSE], subset[descriptor])
            low, high = bootstrap_spearman_ci(
                subset[RESPONSE], subset[descriptor], rng, bootstrap_n
            )
            bootstrap_rows.append(
                {
                    "stacking": stacking,
                    "descriptor": descriptor,
                    "rho": rho,
                    "CI_2.5%": low,
                    "CI_97.5%": high,
                    "bootstrap_n": bootstrap_n,
                    "CI_excludes_zero": bool(low > 0 or high < 0),
                }
            )
    tables["Bootstrap_CI"] = pd.DataFrame(bootstrap_rows)

    partial_rows = []
    for stacking in ("H2", "R5"):
        subset = data[data["stacking"] == stacking]
        start = len(partial_rows)
        for descriptor in PRIMARY_ELECTRONIC_DESCRIPTORS:
            rho, p_value = partial_spearman(
                subset[RESPONSE], subset[descriptor], subset["binding_energy_eV"]
            )
            partial_rows.append(
                {
                    "stacking": stacking,
                    "descriptor": descriptor,
                    "partial_rho_controlling_EB": rho,
                    "p_value": p_value,
                    "n": len(subset),
                }
            )
        p_slice = [row["p_value"] for row in partial_rows[start:]]
        for row, q_value in zip(partial_rows[start:], bh_adjust(p_slice)):
            row["q_BH"] = float(q_value)
    tables["Partial_dcenter_given_EB"] = pd.DataFrame(partial_rows)

    paired = paired_mean(data)
    reciprocal_rows = []
    for analysis, subset in [
        ("H2", data[data["stacking"] == "H2"]),
        ("R5", data[data["stacking"] == "R5"]),
        ("H2-R5 paired mean", paired),
    ]:
        rho, p_value = partial_spearman(
            subset[RESPONSE],
            subset["binding_energy_eV"],
            subset["dopant_d_center_minus_1.2"],
        )
        reciprocal_rows.append(
            {
                "analysis": analysis,
                "partial_rho_EB_controlling_d_center": rho,
                "p_value": p_value,
                "n": len(subset),
            }
        )
    for row, q_value in zip(
        reciprocal_rows, bh_adjust([row["p_value"] for row in reciprocal_rows])
    ):
        row["q_BH"] = float(q_value)
    tables["Partial_EB_given_dcenter"] = pd.DataFrame(reciprocal_rows)

    paired_rows = []
    for descriptor in PRIMARY_ELECTRONIC_DESCRIPTORS:
        rho, p_value = spearman_pair(paired[RESPONSE], paired[descriptor])
        paired_rows.append(
            {
                "descriptor": descriptor,
                "rho": rho,
                "p_value": p_value,
                "n_dopants": len(paired),
                "abs_rho": abs(rho),
            }
        )
    for row, q_value in zip(
        paired_rows, bh_adjust([row["p_value"] for row in paired_rows])
    ):
        row["q_BH"] = float(q_value)
    tables["Paired_H2_R5"] = pd.DataFrame(paired_rows)[
        ["descriptor", "rho", "p_value", "n_dopants", "q_BH", "abs_rho"]
    ]

    eb_electronic_rows = []
    for stacking in ("H2", "R5"):
        subset = data[data["stacking"] == stacking]
        start = len(eb_electronic_rows)
        for descriptor in PRIMARY_ELECTRONIC_DESCRIPTORS:
            rho, p_value = spearman_pair(
                subset["binding_energy_eV"], subset[descriptor]
            )
            eb_electronic_rows.append(
                {
                    "stacking": stacking,
                    "descriptor": descriptor,
                    "rho_with_EB": rho,
                    "p_value": p_value,
                    "n": len(subset),
                    "abs_rho": abs(rho),
                }
            )
        p_slice = [row["p_value"] for row in eb_electronic_rows[start:]]
        for row, q_value in zip(eb_electronic_rows[start:], bh_adjust(p_slice)):
            row["q_BH"] = float(q_value)
    tables["EB_vs_electronic"] = pd.DataFrame(eb_electronic_rows)[
        ["stacking", "descriptor", "rho_with_EB", "p_value", "n", "q_BH", "abs_rho"]
    ]

    eb_bootstrap_rows = []
    for analysis, subset in [
        ("H2", data[data["stacking"] == "H2"]),
        ("R5", data[data["stacking"] == "R5"]),
        ("H2-R5 paired mean", paired),
    ]:
        rho, p_value = spearman_pair(subset[RESPONSE], subset["binding_energy_eV"])
        low, high = bootstrap_spearman_ci(
            subset[RESPONSE], subset["binding_energy_eV"], rng, bootstrap_n
        )
        eb_bootstrap_rows.append(
            {
                "analysis": analysis,
                "rho": rho,
                "CI_2.5%": low,
                "CI_97.5%": high,
                "n": len(subset),
                "p_value": p_value,
            }
        )
    tables["EB_bootstrap"] = pd.DataFrame(eb_bootstrap_rows)

    full_rows = []
    lodo_rows = []
    analyses = [
        ("Spearman: Cq vs EB", "spearman", "binding_energy_eV", None),
        (
            "Spearman: Cq vs d-center",
            "spearman",
            "dopant_d_center_minus_1.2",
            None,
        ),
        (
            "Partial: Cq vs EB | d-center",
            "partial",
            "binding_energy_eV",
            "dopant_d_center_minus_1.2",
        ),
        (
            "Partial: Cq vs d-center | EB",
            "partial",
            "dopant_d_center_minus_1.2",
            "binding_energy_eV",
        ),
    ]
    for stacking in ("H2", "R5"):
        subset = data[data["stacking"] == stacking]
        full_map: dict[str, tuple[float, float]] = {}
        for label, method, descriptor, control in analyses:
            if method == "spearman":
                rho, p_value = spearman_pair(subset[RESPONSE], subset[descriptor])
            else:
                rho, p_value = partial_spearman(
                    subset[RESPONSE], subset[descriptor], subset[control]
                )
            full_map[label] = (rho, p_value)
            full_rows.append(
                {
                    "stacking": stacking,
                    "analysis": label,
                    "n": len(subset),
                    "rho": rho,
                    "p_value": p_value,
                }
            )

        for excluded in sorted(subset["dopant"].unique()):
            reduced = subset[subset["dopant"] != excluded]
            for label, method, descriptor, control in analyses:
                if method == "spearman":
                    rho, p_value = spearman_pair(
                        reduced[RESPONSE], reduced[descriptor]
                    )
                else:
                    rho, p_value = partial_spearman(
                        reduced[RESPONSE], reduced[descriptor], reduced[control]
                    )
                rho_full = full_map[label][0]
                delta = rho - rho_full
                lodo_rows.append(
                    {
                        "stacking": stacking,
                        "excluded_dopant": excluded,
                        "analysis": label,
                        "n": len(reduced),
                        "rho": rho,
                        "p_value": p_value,
                        "rho_full": rho_full,
                        "delta_rho_from_full": delta,
                        "abs_delta_rho": abs(delta),
                    }
                )
    tables["LODO_full_sample"] = pd.DataFrame(full_rows)
    lodo_all = pd.DataFrame(lodo_rows)
    tables["LODO_all"] = lodo_all

    summary_rows = []
    for (stacking, analysis), group in lodo_all.groupby(
        ["stacking", "analysis"], sort=True
    ):
        max_index = group["abs_delta_rho"].idxmax()
        influential = group.loc[max_index]
        full_rho = float(group["rho_full"].iloc[0])
        summary_rows.append(
            {
                "stacking": stacking,
                "analysis": analysis,
                "full_n": 16,
                "full_rho": full_rho,
                "lodo_n_each": 15,
                "lodo_rho_min": float(group["rho"].min()),
                "lodo_rho_max": float(group["rho"].max()),
                "lodo_rho_median": float(group["rho"].median()),
                "same_sign_rate": float(np.mean(np.sign(group["rho"]) == np.sign(full_rho))),
                "p_lt_0.05_rate": float(np.mean(group["p_value"] < 0.05)),
                "most_influential_exclusion": influential["excluded_dopant"],
                "rho_after_most_influential_exclusion": float(influential["rho"]),
                "max_abs_delta_rho": float(influential["abs_delta_rho"]),
            }
        )
    tables["LODO_summary"] = pd.DataFrame(summary_rows)
    return tables


def software_environment(seed: int, bootstrap_n: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["Python", platform.python_version()],
            ["NumPy", np.__version__],
            ["pandas", pd.__version__],
            ["SciPy", scipy.__version__],
            ["statsmodels", statsmodels.__version__],
            ["openpyxl", openpyxl.__version__],
            ["Bootstrap generator", "NumPy PCG64 via default_rng"],
            ["Bootstrap seed", seed],
            ["Bootstrap resamples", bootstrap_n],
        ],
        columns=["Item", "Version or setting"],
    )


def write_workbook(
    output_xlsx: Path,
    tables: dict[str, pd.DataFrame],
    seed: int,
    bootstrap_n: int,
) -> None:
    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        software_environment(seed, bootstrap_n).to_excel(
            writer, sheet_name="README", index=False
        )
        for sheet_name, table in tables.items():
            table.to_excel(writer, sheet_name=sheet_name, index=False)

    workbook = openpyxl.load_workbook(output_xlsx)
    for worksheet in workbook.worksheets:
        worksheet.freeze_panes = "A2"
        worksheet.sheet_view.showGridLines = False
        worksheet.auto_filter.ref = worksheet.dimensions
        for cell in worksheet[1]:
            cell.font = openpyxl.styles.Font(bold=True, color="FFFFFF")
            cell.fill = openpyxl.styles.PatternFill("solid", fgColor="1F4E78")
            cell.alignment = openpyxl.styles.Alignment(
                horizontal="center", vertical="center"
            )
        for column_cells in worksheet.columns:
            letter = openpyxl.utils.get_column_letter(column_cells[0].column)
            max_length = max(
                len(str(cell.value)) if cell.value is not None else 0
                for cell in column_cells
            )
            worksheet.column_dimensions[letter].width = min(max(max_length + 2, 10), 42)
    workbook.save(output_xlsx)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="Original descriptor-matrix CSV")
    parser.add_argument(
        "--revised-csv",
        type=Path,
        default=Path("Supplementary_Data_1_Complete_descriptor_matrix_revised.csv"),
    )
    parser.add_argument(
        "--output-xlsx",
        type=Path,
        default=Path("Supplementary_Data_2_reproduced_seed20260908.xlsx"),
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap-n", type=int, default=DEFAULT_BOOTSTRAP_N)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_revised_csv(args.input_csv, args.revised_csv)
    data = pd.read_csv(args.revised_csv)
    validate_dataset(data)
    tables = build_tables(data, args.seed, args.bootstrap_n)
    write_workbook(args.output_xlsx, tables, args.seed, args.bootstrap_n)

    print(f"Revised descriptor matrix: {args.revised_csv.resolve()}")
    print(f"Reproduced statistical workbook: {args.output_xlsx.resolve()}")
    print(f"Bootstrap seed: {args.seed}; resamples: {args.bootstrap_n}")
    print(software_environment(args.seed, args.bootstrap_n).to_string(index=False))


if __name__ == "__main__":
    main()
