# -*- coding: utf-8 -*-
"""Modelo gaussiano de dispersao de Pasquill-Gifford parametrizado com dados ERA5."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def pasquill_sigmas(x: np.ndarray, stability: str) -> tuple[np.ndarray, np.ndarray]:
    """Calcula desvios padrao horizontal (sigma_y) e vertical (sigma_z) em metros."""
    x_pos = np.maximum(x, 1e-3)
    coeffs = {
        "A": ((0.22, 0.0001), (0.20, 0.0)),
        "B": ((0.16, 0.0001), (0.12, 0.0)),
        "C": ((0.11, 0.0001), (0.08, 0.0002)),
        "D": ((0.08, 0.0001), (0.06, 0.0015)),
        "E": ((0.06, 0.0001), (0.03, 0.0003)),
        "F": ((0.04, 0.0001), (0.016, 0.0003)),
    }
    (ay, by), (az, bz) = coeffs.get(stability.upper(), coeffs["D"])
    sy = ay * x_pos / np.sqrt(1.0 + by * x_pos)
    sz = az * x_pos / np.sqrt(1.0 + bz * x_pos)
    return sy, sz


def gaussian_concentration(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    Q: float,
    u: float,
    H: float,
    stability: str,
) -> np.ndarray:
    """Concentracao C(x, y, z) no modelo gaussiano de pluma continua."""
    u_eff = max(float(u), 0.1)
    sy, sz = pasquill_sigmas(x, stability)
    exp_y = np.exp(-0.5 * (y / np.maximum(sy, 1e-6)) ** 2)
    exp_z = (
        np.exp(-0.5 * ((z - H) / np.maximum(sz, 1e-6)) ** 2)
        + np.exp(-0.5 * ((z + H) / np.maximum(sz, 1e-6)) ** 2)
    )
    denom = 2.0 * np.pi * u_eff * np.maximum(sy, 1e-6) * np.maximum(sz, 1e-6)
    return np.where(x > 0, (Q / denom) * exp_y * exp_z, 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulacao gaussiana da pluma com ERA5")
    parser.add_argument(
        "--timeseries",
        type=Path,
        default=Path("outputs/cpu_pluma_v1/temporal/plume_timeseries.csv"),
    )
    parser.add_argument(
        "--era5-csv",
        type=Path,
        default=None,
        help="CSV opcional com colunas wind_speed_ms, stability_class (A-F)",
    )
    parser.add_argument("--q-rate", type=float, default=1.0, help="Taxa de emissao relativa Q")
    parser.add_argument("--wind-ms", type=float, default=2.5, help="Velocidade do vento u (m/s)")
    parser.add_argument("--stack-h", type=float, default=2.0, help="Altura efetiva da fonte H (m)")
    parser.add_argument("--stability", type=str, default="E", help="Classe Pasquill-Gifford (A-F)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/cpu_pluma_v1/gaussian"),
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ts_df = pd.read_csv(args.timeseries) if args.timeseries.exists() else pd.DataFrame({"t_sec": np.arange(0, 64, dtype=float)})

    era5_df = None
    if args.era5_csv and args.era5_csv.exists():
        era5_df = pd.read_csv(args.era5_csv)

    x_grid = np.linspace(1.0, 200.0, 200)
    y_zero = np.zeros_like(x_grid)
    z_plume = np.full_like(x_grid, args.stack_h)

    sim_rows = []
    for idx, row in ts_df.iterrows():
        t_val = float(row.get("t_sec", idx))
        u_val = float(era5_df.loc[idx, "wind_speed_ms"]) if era5_df is not None and idx < len(era5_df) and "wind_speed_ms" in era5_df.columns else args.wind_ms
        stab_val = str(era5_df.loc[idx, "stability_class"]) if era5_df is not None and idx < len(era5_df) and "stability_class" in era5_df.columns else args.stability

        conc = gaussian_concentration(x_grid, y_zero, z_plume, args.q_rate, u_val, args.stack_h, stab_val)
        sy, sz = pasquill_sigmas(x_grid, stab_val)
        sim_rows.append({
            "t_sec": t_val,
            "wind_speed_ms": round(u_val, 3),
            "stability_class": stab_val,
            "max_conc": float(np.max(conc)),
            "mean_conc": float(np.mean(conc)),
            "sigma_y_100m": float(sy[np.argmin(np.abs(x_grid - 100.0))]),
            "sigma_z_100m": float(sz[np.argmin(np.abs(x_grid - 100.0))]),
        })

    out_df = pd.DataFrame(sim_rows)
    if "area_active_px" in ts_df.columns and len(ts_df) == len(out_df):
        out_df["area_active_px"] = ts_df["area_active_px"].values
        valid = out_df[["area_active_px", "sigma_y_100m"]].dropna()
        corr = float(valid["area_active_px"].corr(valid["sigma_y_100m"])) if len(valid) > 1 and valid["area_active_px"].std() > 0 else np.nan
    else:
        corr = np.nan

    out_csv = args.out_dir / "gaussian_plume_sim.csv"
    out_df.to_csv(out_csv, index=False)

    summary = {
        "steps": int(len(out_df)),
        "q_rate": args.q_rate,
        "stack_h_m": args.stack_h,
        "default_wind_ms": args.wind_ms,
        "default_stability": args.stability,
        "corr_area_sigma_y_100m": None if np.isnan(corr) else round(corr, 4),
        "output_csv": str(out_csv),
    }
    (args.out_dir / "gaussian_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
