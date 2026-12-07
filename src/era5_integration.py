from pathlib import Path
from typing import Any

import cdsapi
import numpy as np
import pandas as pd
import xarray as xr
import yaml


def download_era5_for_window(
    config_path: str,
    lat: float,
    lon: float,
    start_utc: str,
    end_utc: str,
    out_nc: str,
    margin_deg: float = 0.5,
) -> Path:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ecfg = cfg["era5"]
    t0 = pd.to_datetime(start_utc, utc=True).floor("h")
    t1 = pd.to_datetime(end_utc, utc=True).ceil("h")
    times = pd.date_range(t0, t1, freq="1h", tz="UTC")

    request = {
        "product_type": ["reanalysis"],
        "variable": ecfg["variables"],
        "year": sorted({f"{t.year:04d}" for t in times}),
        "month": sorted({f"{t.month:02d}" for t in times}),
        "day": sorted({f"{t.day:02d}" for t in times}),
        "time": sorted({f"{t.hour:02d}:00" for t in times}),
        "data_format": "netcdf",
        "area": [lat + margin_deg, lon - margin_deg, lat - margin_deg, lon + margin_deg],
    }

    out_path = Path(out_nc)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    client.retrieve(ecfg["dataset"], request, str(out_path))
    return out_path


def wind_vector_to_speed_and_heading(u: float, v: float) -> tuple[float, float, float]:
    speed = float(np.hypot(u, v))
    heading_to_deg = float((np.degrees(np.arctan2(u, v)) + 360.0) % 360.0)
    meteorological_from_deg = float((heading_to_deg + 180.0) % 360.0)
    return speed, heading_to_deg, meteorological_from_deg


def project_wind_to_camera_horizontal(u: float, v: float, camera_azimuth_deg: float) -> float:
    az_rad = np.radians(camera_azimuth_deg)
    right_east = np.cos(az_rad)
    right_north = -np.sin(az_rad)
    return float(u * right_east + v * right_north)


def associate_era5_to_tracks(
    tracks_csv: str,
    frames_index_csv: str,
    era5_nc: str,
    out_csv: str,
    method: str = "interp",
) -> pd.DataFrame:
    tracks = pd.read_csv(tracks_csv)
    index_df = pd.read_csv(frames_index_csv)[
        ["frame_id", "latitude", "longitude", "camera_azimuth_deg", "location_uncertainty_m"]
    ].drop_duplicates("frame_id")

    merged = tracks.merge(index_df, on="frame_id", how="left")
    ds = xr.open_dataset(era5_nc)

    time_dim = "valid_time" if "valid_time" in ds.dims or "valid_time" in ds.coords else "time"
    u_var = "u10" if "u10" in ds.data_vars else "10m_u_component_of_wind"
    v_var = "v10" if "v10" in ds.data_vars else "10m_v_component_of_wind"
    t_var = "t2m" if "t2m" in ds.data_vars else "2m_temperature"
    p_var = "tp" if "tp" in ds.data_vars else "total_precipitation"

    enriched_rows: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        t_naive = pd.to_datetime(row["timestamp_utc"], utc=True).tz_convert(None)
        lat = float(row["latitude"])
        lon = float(row["longitude"])

        if method == "nearest":
            sample = ds.sel({time_dim: t_naive, "latitude": lat, "longitude": lon}, method="nearest")
        else:
            sample = ds.interp({time_dim: t_naive, "latitude": lat, "longitude": lon}, method="linear")

        u10 = float(sample[u_var].values)
        v10 = float(sample[v_var].values)
        t2m_c = float(sample[t_var].values) - 273.15 if t_var in ds.data_vars else np.nan
        tp_mm = float(sample[p_var].values) * 1000.0 if p_var in ds.data_vars else np.nan

        speed, heading_to, met_from = wind_vector_to_speed_and_heading(u10, v10)
        cam_az = float(row["camera_azimuth_deg"]) if pd.notna(row["camera_azimuth_deg"]) else np.nan
        wind_proj_right = project_wind_to_camera_horizontal(u10, v10, cam_az) if pd.notna(cam_az) else np.nan

        du = row.get("delta_u_px", np.nan)
        sign_compatible = (
            bool(np.sign(du) == np.sign(wind_proj_right))
            if pd.notna(du) and pd.notna(wind_proj_right) and abs(du) > 1e-3 and abs(wind_proj_right) > 1e-3
            else None
        )

        rec = row.to_dict()
        rec.update(
            {
                "era5_method": method,
                "era5_u10_m_s": round(u10, 4),
                "era5_v10_m_s": round(v10, 4),
                "era5_wind_speed_m_s": round(speed, 4),
                "era5_wind_heading_to_deg": round(heading_to, 2),
                "era5_wind_from_deg": round(met_from, 2),
                "era5_t2m_c": round(t2m_c, 2) if pd.notna(t2m_c) else np.nan,
                "era5_tp_mm": round(tp_mm, 4) if pd.notna(tp_mm) else np.nan,
                "wind_projected_cam_x_m_s": round(wind_proj_right, 4) if pd.notna(wind_proj_right) else np.nan,
                "horizontal_sign_compatible": sign_compatible,
            }
        )
        enriched_rows.append(rec)

    out_df = pd.DataFrame(enriched_rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    return out_df
