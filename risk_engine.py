"""Deterministic physics-informed cyclone risk engine for Mumbai.

All numerical scores, IMD intensity classes, 4-stage warning equivalents,
and ward-level exposure rankings are computed deterministically here so the
two LLM agents are strictly grounded in verifiable numbers (no invented math).
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from config import IMD_INTENSITY_SCALE, MUMBAI_WARDS

PROB_SCORE = {"NIL": 0.0, "LOW": 25.0, "MODERATE": 60.0, "HIGH": 95.0, "UNKNOWN": 10.0}


def classify_imd_intensity(sustained_wind_kmh: float) -> Dict[str, Any]:
    for row in IMD_INTENSITY_SCALE:
        if row["min_kmh"] <= sustained_wind_kmh <= row["max_kmh"]:
            return row
    return IMD_INTENSITY_SCALE[-1]


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _four_stage_warning(score: float, active_cyclone: bool) -> Dict[str, str]:
    """Map risk index to IMD's 4-stage warning framework (informational proxy only)."""
    if score >= 75:
        return {
            "stage": "Stage 3 — Cyclone Warning (Proxy)",
            "level": "CRITICAL",
            "color": "#ef4444",
            "summary": "High gale/surge/rain threat. Activate evacuation, halt coastal movement & await official IMD/BMC directives.",
        }
    if score >= 52:
        return {
            "stage": "Stage 2 — Cyclone Alert (Proxy)",
            "level": "HIGH",
            "color": "#f97316",
            "summary": "Significant squally winds, rain or storm-surge risk. Stage NDRF/BMC assets and advise fisherfolk to stay ashore.",
        }
    if score >= 28 or active_cyclone:
        return {
            "stage": "Stage 1 — Pre-Cyclone Watch (Proxy)",
            "level": "MODERATE",
            "color": "#f59e0b",
            "summary": "Developing weather/coastal signal under monitoring. Keep emergency kits ready and track official IMD updates.",
        }
    return {
        "stage": "Normal — No Active Cyclone Warning",
        "level": "LOW",
        "color": "#10b981",
        "summary": "Benign synoptic conditions over Mumbai coast. Routine RSMC Arabian Sea monitoring continues.",
    }


def _estimate_storm_surge_m(peak_wind_kmh: float, min_pressure_hpa: float, wave_m: float) -> float:
    if peak_wind_kmh < 40 and min_pressure_hpa > 1005:
        return 0.0
    wind_factor = max(0.0, (peak_wind_kmh - 35.0) / 80.0) * 1.15
    pressure_factor = max(0.0, (1010.0 - min_pressure_hpa) / 100.0) * 1.8
    wave_factor = max(0.0, (wave_m - 2.0) * 0.14)
    return round(min(4.5, wind_factor + pressure_factor + wave_factor), 2)


def compute_risk_assessment(telemetry: Dict[str, Any], primary_station: str = "santacruz") -> Dict[str, Any]:
    """Compute holistic Mumbai cyclone risk, 72h forecast peaks, and 12-ward exposure matrix."""
    stations = telemetry.get("stations", {})
    st_cur = stations.get(primary_station) or stations.get("santacruz", {})
    offshore = stations.get("offshore", st_cur)
    marine_cur = telemetry.get("marine", {}).get("current", {})
    rsmc = telemetry.get("rsmc", {})
    sachet = telemetry.get("sachet", {})

    cur_wind = float(st_cur.get("wind_kmh", 0.0))
    cur_gust = float(st_cur.get("gust_kmh", 0.0))
    off_wind = float(offshore.get("wind_kmh", cur_wind))
    cur_pressure = float(st_cur.get("pressure_hpa", 1013.0))
    dp3 = float(st_cur.get("pressure_drop_3h", 0.0))
    dp24 = float(st_cur.get("pressure_drop_24h", 0.0))
    cur_rain = float(st_cur.get("precip_mm", 0.0))
    cur_wave = float(marine_cur.get("wave_height_m", 0.0))
    cur_swell = float(marine_cur.get("swell_height_m", 0.0))

    # 72-hour forecast peaks from selected station + marine
    df_wx: pd.DataFrame = telemetry.get("hourly_weather", {}).get(primary_station, pd.DataFrame())
    df_mar: pd.DataFrame = telemetry.get("marine", {}).get("hourly", pd.DataFrame())

    if not df_wx.empty:
        peak_wind_72h = float(df_wx["wind_kmh"].max())
        peak_gust_72h = float(df_wx["gust_kmh"].max())
        min_pressure_72h = float(df_wx["pressure_hpa"].min())
        total_rain_72h = float(df_wx["precip_mm"].sum())
        peak_rain_hr_72h = float(df_wx["precip_mm"].max())
    else:
        peak_wind_72h = cur_wind
        peak_gust_72h = cur_gust
        min_pressure_72h = cur_pressure
        total_rain_72h = cur_rain
        peak_rain_hr_72h = cur_rain

    peak_wave_72h = float(df_mar["wave_height_m"].max()) if not df_mar.empty else cur_wave

    # Component scores (0-100 each)
    effective_wind = max(cur_wind, peak_wind_72h * 0.9, off_wind * 0.85)
    wind_score = _clamp((effective_wind / 118.0) * 100.0)
    pressure_score = _clamp(((1010.0 - min(cur_pressure, min_pressure_72h)) / 32.0) * 100.0)
    dp_score = _clamp((abs(min(0.0, dp24)) / 18.0) * 100.0)
    wave_score = _clamp((max(cur_wave, peak_wave_72h) / 5.5) * 100.0)
    rain_score = _clamp((max(cur_rain, peak_rain_hr_72h) / 40.0) * 100.0)

    probs = rsmc.get("cyclogenesis_168h", {})
    max_prob_score = max([PROB_SCORE.get(str(v).upper(), 0.0) for v in probs.values()] or [0.0])

    sachet_mumbai_count = len(sachet.get("mumbai_maharashtra_alerts", []))
    alert_bonus = 10.0 if rsmc.get("active_cyclone") else 0.0
    alert_bonus += min(8.0, sachet_mumbai_count * 3.0)

    # Weighted composite risk index (0-100)
    composite = (
        0.30 * wind_score
        + 0.20 * pressure_score
        + 0.12 * dp_score
        + 0.13 * wave_score
        + 0.10 * rain_score
        + 0.15 * max_prob_score
        + alert_bonus
    )
    risk_score = round(_clamp(composite), 1)

    imd_class = classify_imd_intensity(max(cur_wind, peak_wind_72h))
    stage_info = _four_stage_warning(risk_score, bool(rsmc.get("active_cyclone")))
    surge_m = _estimate_storm_surge_m(peak_wind_72h, min_pressure_72h, peak_wave_72h)

    # Ward-level exposure scoring
    ward_rows: List[Dict[str, Any]] = []
    for w in MUMBAI_WARDS:
        coastal_exp = float(w["coastal_exposure"])
        drain_exp = float(w["drainage_risk"])
        elev = float(w["elevation_m"])
        elev_vuln = _clamp((7.0 - elev) / 5.0, 0.2, 1.0)

        ward_score = round(
            _clamp(
                risk_score * (0.48 + 0.30 * coastal_exp + 0.22 * drain_exp)
                + (wave_score * 0.12 * coastal_exp)
                + (rain_score * 0.12 * drain_exp)
                + (elev_vuln * 3.5 if risk_score >= 30 else 0.0)
            ),
            1,
        )
        if ward_score >= 70:
            tier = "CRITICAL"
            color = [239, 68, 68, 200]
            action = "Pre-stage boats/NDRF; alert low-lying residents for potential evacuation."
        elif ward_score >= 48:
            tier = "HIGH"
            color = [249, 115, 22, 190]
            action = "Activate dewatering pumps, clear seafront promenades & ready shelters."
        elif ward_score >= 25:
            tier = "MODERATE"
            color = [245, 158, 11, 180]
            action = "Monitor drains/tide timings; keep ward rapid-response team on standby."
        else:
            tier = "LOW"
            color = [16, 185, 129, 175]
            action = "Routine monitoring and standard pre-monsoon drainage maintenance."

        ward_rows.append(
            {
                "ward": w["ward"],
                "name": w["name"],
                "lat": w["lat"],
                "lon": w["lon"],
                "elevation_m": elev,
                "coastal_exposure": round(coastal_exp, 2),
                "drainage_risk": round(drain_exp, 2),
                "risk_score": ward_score,
                "tier": tier,
                "color": color,
                "radius_m": int(750 + ward_score * 16),
                "shelter_hub": w["shelter_hub"],
                "recommended_action": action,
            }
        )

    ward_df = pd.DataFrame(ward_rows).sort_values("risk_score", ascending=False).reset_index(drop=True)

    # Hourly 72h risk index series for chart
    risk_timeline = pd.DataFrame()
    if not df_wx.empty:
        tmp = df_wx[["time", "wind_kmh", "gust_kmh", "pressure_hpa", "precip_mm"]].copy()
        w_s = (tmp["wind_kmh"] / 118.0).clip(0, 1) * 100.0
        p_s = ((1010.0 - tmp["pressure_hpa"]) / 32.0).clip(0, 1) * 100.0
        r_s = (tmp["precip_mm"] / 40.0).clip(0, 1) * 100.0
        tmp["hourly_risk_index"] = (0.45 * w_s + 0.30 * p_s + 0.15 * r_s + 0.10 * max_prob_score).clip(0, 100).round(1)
        risk_timeline = tmp

    return {
        "risk_score": risk_score,
        "risk_level": stage_info["level"],
        "risk_color": stage_info["color"],
        "warning_stage": stage_info["stage"],
        "warning_summary": stage_info["summary"],
        "imd_class_code": imd_class["code"],
        "imd_class_name": imd_class["name"],
        "imd_class_color": imd_class["color"],
        "estimated_storm_surge_m": surge_m,
        "peak_wind_72h_kmh": round(peak_wind_72h, 1),
        "peak_gust_72h_kmh": round(peak_gust_72h, 1),
        "min_pressure_72h_hpa": round(min_pressure_72h, 1),
        "total_rain_72h_mm": round(total_rain_72h, 1),
        "peak_rain_hr_72h_mm": round(peak_rain_hr_72h, 1),
        "peak_wave_72h_m": round(peak_wave_72h, 2),
        "current_wind_kmh": round(cur_wind, 1),
        "current_gust_kmh": round(cur_gust, 1),
        "current_pressure_hpa": round(cur_pressure, 1),
        "pressure_drop_3h_hpa": dp3,
        "pressure_drop_24h_hpa": dp24,
        "current_rain_mm": round(cur_rain, 1),
        "current_wave_m": round(cur_wave, 2),
        "current_swell_m": round(cur_swell, 2),
        "component_scores": {
            "Wind Intensity": round(wind_score, 1),
            "Pressure Anomaly": round(pressure_score, 1),
            "24h Pressure Drop": round(dp_score, 1),
            "Arabian Sea Waves": round(wave_score, 1),
            "Rainfall Intensity": round(rain_score, 1),
            "RSMC Cyclogenesis": round(max_prob_score, 1),
        },
        "wards_df": ward_df,
        "high_risk_wards_count": int((ward_df["tier"].isin(["HIGH", "CRITICAL"])).sum()),
        "critical_wards_count": int((ward_df["tier"] == "CRITICAL").sum()),
        "risk_timeline": risk_timeline,
        "primary_station": primary_station,
    }
