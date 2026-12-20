"""Live IMD RSMC New Delhi, NDMA SACHET, and Open-Meteo data ingestion layer.

Data honesty policy:
- Never fabricate live IMD readings. Every feed carries an explicit `status`
  ('LIVE', 'DEGRADED', 'OFFLINE', or 'SIMULATED_DRILL') and source URL.
- Live IMD RSMC New Delhi bulletins are parsed directly from official HTML/PDF.
- Live station-coordinate weather & marine telemetry comes from Open-Meteo for
  IMD Mumbai Santacruz (43003), Colaba (43057), and an offshore Arabian Sea point
  (because city.imd.gov.in JSON API requires static IP whitelisting).
"""

from __future__ import annotations

import io
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

from config import (
    IMD_CYCLONE_INFO_URL,
    IST_OFFSET_HOURS,
    MUMBAI_STATIONS,
    NDMA_SACHET_RSS_URL,
    OPEN_METEO_MARINE_URL,
    OPEN_METEO_WEATHER_URL,
    REQUEST_TIMEOUT_SECONDS,
    RMC_MUMBAI_URL,
    RSMC_BASE_URL,
    RSMC_HOME_URL,
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; MumbaiCycloneMonitor/1.0; "
        "Educational Disaster-Preparedness Dashboard)"
    )
}
IST = timezone(timedelta(hours=IST_OFFSET_HOURS))


def now_ist_str() -> str:
    return datetime.now(IST).strftime("%d %b %Y, %H:%M IST")


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _parse_cyclogenesis_table(text: str) -> Dict[str, str]:
    """Extract the 7x24h cyclogenesis probability buckets after the Arabian Sea table header."""
    buckets = ["0-24h", "24-48h", "48-72h", "72-96h", "96-120h", "120-144h", "144-168h"]
    default_map = {b: "UNKNOWN" for b in buckets}
    if not text:
        return default_map

    # Look specifically inside the Arabian Sea section first
    upper = text.upper()
    as_idx = upper.find("ARABIAN SEA:")
    search_slice = text[as_idx:] if as_idx != -1 else text
    m = re.search(
        r"144-168\s*HOURS\s+((?:NIL|LOW|MODERATE|HIGH)(?:\s+(?:NIL|LOW|MODERATE|HIGH)){6})",
        search_slice,
        flags=re.IGNORECASE,
    )
    if m:
        vals = [v.upper() for v in m.group(1).split()]
        if len(vals) == 7:
            return dict(zip(buckets, vals))

    # Fallback: scan for 7 consecutive probability keywords near "CYCLOGENESIS"
    cy_idx = search_slice.upper().find("CYCLOGENESIS")
    if cy_idx != -1:
        sub = search_slice[cy_idx : cy_idx + 500]
        tokens = re.findall(r"\b(NIL|LOW|MODERATE|HIGH)\b", sub.upper())
        # Filter legend tokens ("NIL:0%" won't match word boundary if preceded by :) — grab trailing 7
        if len(tokens) >= 7:
            return dict(zip(buckets, tokens[-7:]))
    return default_map


def _extract_section(full_text: str, start_marker: str, end_markers: List[str]) -> str:
    upper = full_text.upper()
    start = upper.find(start_marker.upper())
    if start == -1:
        return ""
    slice_txt = full_text[start:]
    end_pos = len(slice_txt)
    for marker in end_markers:
        idx = slice_txt.upper().find(marker.upper(), len(start_marker))
        if idx != -1 and idx < end_pos:
            end_pos = idx
    return _clean_text(slice_txt[:end_pos])


def fetch_imd_rsmc_bulletin() -> Dict[str, Any]:
    """Fetch and parse live IMD RSMC New Delhi cyclone portal + Tropical Weather Outlook PDF."""
    result: Dict[str, Any] = {
        "source": "IMD RSMC New Delhi",
        "source_url": RSMC_HOME_URL,
        "status": "OFFLINE",
        "fetched_at_ist": now_ist_str(),
        "active_cyclone": False,
        "active_flags": [],
        "outlook_title": "Unavailable",
        "outlook_issued": "Unknown",
        "outlook_pdf_url": RSMC_HOME_URL,
        "national_bulletin_url": RSMC_HOME_URL,
        "track_pdf_url": "",
        "arabian_sea_summary": "Could not retrieve live IMD RSMC bulletin.",
        "bay_of_bengal_summary": "Could not retrieve live IMD RSMC bulletin.",
        "cyclogenesis_168h": {
            b: "UNKNOWN"
            for b in ["0-24h", "24-48h", "48-72h", "72-96h", "96-120h", "120-144h", "144-168h"]
        },
        "rmc_mumbai_url": RMC_MUMBAI_URL,
        "cyclone_info_url": IMD_CYCLONE_INFO_URL,
        "error": None,
    }

    try:
        resp = requests.get(RSMC_HOME_URL, timeout=REQUEST_TIMEOUT_SECONDS, headers=HEADERS)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        bulletins_to_check = [
            "tcac bulletin",
            "hourly bulletin",
            "storm surge guidance",
            "quadrant wind bulletin",
            "heavy rainfall",
        ]
        active_flags: List[str] = []
        outlook_pdf_url = ""
        outlook_title = ""

        for a in soup.find_all("a", href=True):
            txt = _clean_text(a.get_text(" "))
            href = a["href"].strip()
            low_txt = txt.lower()
            low_href = href.lower()
            full_url = urljoin(RSMC_BASE_URL, href)

            if "tropical weather outlook based on" in low_txt and low_href.endswith(".pdf"):
                outlook_title = txt
                outlook_pdf_url = full_url
            elif low_txt == "tropical weather outlook" and not outlook_pdf_url and low_href.endswith(".pdf"):
                outlook_pdf_url = full_url
                outlook_title = txt
            elif low_txt == "national bulletin" and low_href.endswith(".pdf"):
                result["national_bulletin_url"] = full_url
            elif low_txt == "observed & forecast track" and low_href.endswith(".pdf"):
                result["track_pdf_url"] = full_url

            for bname in bulletins_to_check:
                if low_txt == bname:
                    if "no cyclone" not in low_href and href != "#":
                        active_flags.append(bname.title())

        result["active_flags"] = sorted(set(active_flags))
        result["active_cyclone"] = len(result["active_flags"]) > 0
        if outlook_pdf_url:
            result["outlook_pdf_url"] = outlook_pdf_url
        if outlook_title:
            result["outlook_title"] = outlook_title
            m_date = re.search(r"based on\s+(.+)$", outlook_title, flags=re.IGNORECASE)
            if m_date:
                result["outlook_issued"] = m_date.group(1).strip()

        # Download & parse the latest Tropical Weather Outlook PDF
        if outlook_pdf_url:
            pdf_resp = requests.get(outlook_pdf_url, timeout=REQUEST_TIMEOUT_SECONDS + 5, headers=HEADERS)
            pdf_resp.raise_for_status()
            reader = PdfReader(io.BytesIO(pdf_resp.content))
            full_pdf_text = "\n".join((p.extract_text() or "") for p in reader.pages[:3])

            as_text = _extract_section(
                full_pdf_text,
                "ARABIAN SEA:",
                ["Remarks", "Cloud distribution:", "Probability of cyclogenesis"],
            )
            bob_text = _extract_section(
                full_pdf_text,
                "BAY OF BENGAL:",
                ["ARABIAN SEA:"],
            )

            # Trim excessive boilerplate from BOB / AS summaries
            if bob_text:
                result["bay_of_bengal_summary"] = bob_text[:1100]
            if as_text:
                # Remove inline table legend tail if captured
                as_clean = re.sub(r"\*PROBABILITY OF CYCLOGENESIS.*$", "", as_text, flags=re.IGNORECASE).strip()
                result["arabian_sea_summary"] = as_clean[:900] if as_clean else as_text[:900]

            result["cyclogenesis_168h"] = _parse_cyclogenesis_table(full_pdf_text)

            # Fallback date parsing from PDF header
            if result["outlook_issued"] == "Unknown":
                m_hdr = re.search(r"DATED\s+(\d{2}\.\d{2}\.\d{4})", full_pdf_text, flags=re.IGNORECASE)
                if m_hdr:
                    result["outlook_issued"] = m_hdr.group(1)

            result["status"] = "LIVE"
        else:
            result["status"] = "DEGRADED"
    except Exception as exc:
        result["status"] = "OFFLINE"
        result["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"

    return result


def fetch_ndma_sachet_alerts() -> Dict[str, Any]:
    """Fetch and parse live NDMA SACHET CAP disaster alert feed, filtering Mumbai/Maharashtra relevance."""
    keywords_mumbai = [
        "mumbai",
        "maharashtra",
        "konkan",
        "thane",
        "palghar",
        "raigad",
        "ratnagiri",
        "sindhudurg",
        "arabian sea",
        "cyclone",
        "cyclonic",
        "high wave",
        "storm surge",
        "squall",
    ]
    out: Dict[str, Any] = {
        "source": "NDMA SACHET CAP Feed",
        "source_url": NDMA_SACHET_RSS_URL,
        "status": "OFFLINE",
        "fetched_at_ist": now_ist_str(),
        "total_national_alerts": 0,
        "mumbai_maharashtra_alerts": [],
        "sample_national_alerts": [],
        "error": None,
    }
    try:
        resp = requests.get(NDMA_SACHET_RSS_URL, timeout=REQUEST_TIMEOUT_SECONDS, headers=HEADERS)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        dds = soup.find_all("dd")
        dts = soup.find_all("dt")

        parsed: List[Dict[str, str]] = []
        matched: List[Dict[str, str]] = []

        for idx, dd in enumerate(dds):
            a = dd.find("a", href=True)
            msg = _clean_text(a.get_text(" ")) if a else _clean_text(dd.get_text(" "))
            link = a["href"] if a else NDMA_SACHET_RSS_URL
            ts = _clean_text(dts[idx].get_text(" ")) if idx < len(dts) else ""
            if not msg:
                continue
            item = {"message": msg, "published": ts, "link": link}
            parsed.append(item)
            low = msg.lower()
            if any(kw in low for kw in keywords_mumbai):
                matched.append(item)

        out["total_national_alerts"] = len(parsed)
        out["mumbai_maharashtra_alerts"] = matched[:15]
        out["sample_national_alerts"] = parsed[:6]
        out["status"] = "LIVE"
    except Exception as exc:
        out["status"] = "OFFLINE"
        out["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
    return out


def _fetch_single_station_weather(lat: float, lon: float) -> Tuple[Dict[str, Any], pd.DataFrame]:
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "temperature_2m,relative_humidity_2m,apparent_temperature,"
            "precipitation,rain,weather_code,cloud_cover,pressure_msl,"
            "wind_speed_10m,wind_direction_10m,wind_gusts_10m"
        ),
        "hourly": (
            "temperature_2m,relative_humidity_2m,precipitation,pressure_msl,"
            "wind_speed_10m,wind_gusts_10m,wind_direction_10m,cloud_cover"
        ),
        "forecast_days": 4,
        "past_days": 1,
        "timezone": "Asia/Kolkata",
        "wind_speed_unit": "kmh",
    }
    resp = requests.get(OPEN_METEO_WEATHER_URL, params=params, timeout=REQUEST_TIMEOUT_SECONDS, headers=HEADERS)
    resp.raise_for_status()
    data = resp.json()
    current = data.get("current", {}) or {}
    hourly = data.get("hourly", {}) or {}

    df = pd.DataFrame(
        {
            "time": pd.to_datetime(hourly.get("time", [])),
            "temp_c": hourly.get("temperature_2m", []),
            "humidity_pct": hourly.get("relative_humidity_2m", []),
            "precip_mm": hourly.get("precipitation", []),
            "pressure_hpa": hourly.get("pressure_msl", []),
            "wind_kmh": hourly.get("wind_speed_10m", []),
            "gust_kmh": hourly.get("wind_gusts_10m", []),
            "wind_dir_deg": hourly.get("wind_direction_10m", []),
            "cloud_pct": hourly.get("cloud_cover", []),
        }
    )
    return current, df


def _fetch_marine_data(lat: float, lon: float) -> Tuple[Dict[str, Any], pd.DataFrame]:
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "wave_height,wave_direction,wave_period,swell_wave_height",
        "hourly": "wave_height,swell_wave_height,wave_period",
        "forecast_days": 4,
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(OPEN_METEO_MARINE_URL, params=params, timeout=REQUEST_TIMEOUT_SECONDS, headers=HEADERS)
    resp.raise_for_status()
    data = resp.json()
    current = data.get("current", {}) or {}
    hourly = data.get("hourly", {}) or {}
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(hourly.get("time", [])),
            "wave_height_m": hourly.get("wave_height", []),
            "swell_height_m": hourly.get("swell_wave_height", []),
            "wave_period_s": hourly.get("wave_period", []),
        }
    )
    return current, df


def _compute_pressure_drops(df: pd.DataFrame, current_pressure: float) -> Tuple[float, float]:
    """Compute approximate 3-hour and 24-hour MSL pressure change (negative = falling)."""
    if df.empty or "pressure_hpa" not in df.columns:
        return 0.0, 0.0
    now_naive = datetime.now(IST).replace(tzinfo=None)
    past = df[df["time"] <= now_naive].dropna(subset=["pressure_hpa"])
    if past.empty:
        return 0.0, 0.0
    p_3h = float(past.iloc[-4]["pressure_hpa"]) if len(past) >= 4 else float(past.iloc[0]["pressure_hpa"])
    p_24h = float(past.iloc[-25]["pressure_hpa"]) if len(past) >= 25 else float(past.iloc[0]["pressure_hpa"])
    return round(current_pressure - p_3h, 2), round(current_pressure - p_24h, 2)


def fetch_live_mumbai_telemetry() -> Dict[str, Any]:
    """Aggregate live data from IMD RSMC New Delhi, NDMA SACHET, and Open-Meteo (Santacruz, Colaba, Offshore)."""
    rsmc = fetch_imd_rsmc_bulletin()
    sachet = fetch_ndma_sachet_alerts()

    stations_data: Dict[str, Any] = {}
    hourly_frames: Dict[str, pd.DataFrame] = {}
    weather_status = "LIVE"
    weather_error: Optional[str] = None

    for key, st in MUMBAI_STATIONS.items():
        try:
            cur, df = _fetch_single_station_weather(st.lat, st.lon)
            p_now = float(cur.get("pressure_msl", 1013.0) or 1013.0)
            dp3, dp24 = _compute_pressure_drops(df, p_now)
            stations_data[key] = {
                "code": st.code,
                "name": st.name,
                "label": st.label,
                "lat": st.lat,
                "lon": st.lon,
                "temp_c": float(cur.get("temperature_2m", 0.0) or 0.0),
                "feels_like_c": float(cur.get("apparent_temperature", 0.0) or 0.0),
                "humidity_pct": float(cur.get("relative_humidity_2m", 0.0) or 0.0),
                "precip_mm": float(cur.get("precipitation", 0.0) or 0.0),
                "pressure_hpa": p_now,
                "pressure_drop_3h": dp3,
                "pressure_drop_24h": dp24,
                "wind_kmh": float(cur.get("wind_speed_10m", 0.0) or 0.0),
                "gust_kmh": float(cur.get("wind_gusts_10m", 0.0) or 0.0),
                "wind_dir_deg": float(cur.get("wind_direction_10m", 0.0) or 0.0),
                "cloud_pct": float(cur.get("cloud_cover", 0.0) or 0.0),
                "observed_at": cur.get("time", ""),
            }
            # Keep only next 72 hours starting from now for forecast charts
            now_naive = datetime.now(IST).replace(tzinfo=None) - timedelta(hours=1)
            df_future = df[df["time"] >= now_naive].head(72).copy()
            hourly_frames[key] = df_future if not df_future.empty else df.tail(72).copy()
        except Exception as exc:
            weather_status = "DEGRADED"
            weather_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            stations_data[key] = {
                "code": st.code,
                "name": st.name,
                "label": st.label,
                "lat": st.lat,
                "lon": st.lon,
                "temp_c": 27.0,
                "feels_like_c": 28.0,
                "humidity_pct": 68.0,
                "precip_mm": 0.0,
                "pressure_hpa": 1013.0,
                "pressure_drop_3h": 0.0,
                "pressure_drop_24h": 0.0,
                "wind_kmh": 12.0,
                "gust_kmh": 20.0,
                "wind_dir_deg": 320.0,
                "cloud_pct": 25.0,
                "observed_at": "Offline fallback",
            }
            hourly_frames[key] = pd.DataFrame()

    if len([k for k in hourly_frames if not hourly_frames[k].empty]) == 0:
        weather_status = "OFFLINE"

    marine_status = "LIVE"
    marine_error: Optional[str] = None
    offshore_st = MUMBAI_STATIONS["offshore"]
    try:
        m_cur, m_df = _fetch_marine_data(offshore_st.lat, offshore_st.lon)
        marine_current = {
            "wave_height_m": float(m_cur.get("wave_height", 0.0) or 0.0),
            "swell_height_m": float(m_cur.get("swell_wave_height", 0.0) or 0.0),
            "wave_period_s": float(m_cur.get("wave_period", 0.0) or 0.0),
            "wave_dir_deg": float(m_cur.get("wave_direction", 0.0) or 0.0),
            "observed_at": m_cur.get("time", ""),
        }
        marine_hourly = m_df.head(72).copy()
    except Exception as exc:
        marine_status = "OFFLINE"
        marine_error = f"{type(exc).__name__}: {str(exc)[:160]}"
        marine_current = {
            "wave_height_m": 0.0,
            "swell_height_m": 0.0,
            "wave_period_s": 0.0,
            "wave_dir_deg": 0.0,
            "observed_at": "Unavailable",
        }
        marine_hourly = pd.DataFrame()

    return {
        "mode": "LIVE",
        "mode_label": "Live IMD RSMC + NDMA SACHET + Open-Meteo Telemetry",
        "is_simulated": False,
        "fetched_at_ist": now_ist_str(),
        "rsmc": rsmc,
        "sachet": sachet,
        "stations": stations_data,
        "hourly_weather": hourly_frames,
        "marine": {
            "status": marine_status,
            "error": marine_error,
            "current": marine_current,
            "hourly": marine_hourly,
            "source_url": OPEN_METEO_MARINE_URL,
        },
        "source_status": {
            "IMD RSMC New Delhi": rsmc["status"],
            "NDMA SACHET CAP": sachet["status"],
            "Open-Meteo Weather": weather_status,
            "Open-Meteo Marine": marine_status,
        },
        "weather_error": weather_error,
    }


def build_drill_scenario(scenario_key: str) -> Dict[str, Any]:
    """Build an explicitly watermarked SIMULATED DRILL dataset for training/demo purposes."""
    base_time = datetime.now(IST).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    hours = [base_time + timedelta(hours=i) for i in range(72)]
    t = np.arange(72, dtype=float)

    if scenario_key == "depression_watch":
        label = "SIMULATED DRILL — Arabian Sea Depression Watch"
        peak_wind = 56.0
        peak_gust = 78.0
        min_pressure = 998.0
        peak_rain = 24.0
        peak_wave = 3.8
        cur_wind = 44.0
        cur_gust = 62.0
        cur_pressure = 1002.4
        cur_dp3 = -2.1
        cur_dp24 = -6.8
        cur_rain = 12.4
        cur_wave = 2.9
        cur_swell = 2.1
        prob_map = {
            "0-24h": "MODERATE",
            "24-48h": "HIGH",
            "48-72h": "MODERATE",
            "72-96h": "LOW",
            "96-120h": "NIL",
            "120-144h": "NIL",
            "144-168h": "NIL",
        }
        as_text = (
            "[SIMULATED DRILL] A well-marked low-pressure area over East-Central Arabian Sea "
            "approx. 380 km west-southwest of Mumbai is likely to concentrate into a Deep Depression "
            "during the next 24–36 hours. Squally weather with wind speeds 45–55 km/h gusting to 65 km/h "
            "along Maharashtra–Konkan coast."
        )
        sachet_alerts = [
            {
                "message": "[SIMULATED DRILL] Heavy Rainfall & Squally Wind Watch for Mumbai, Thane, Raigad & Palghar over next 48 hours. Fisherfolk advised not to venture into Arabian Sea.",
                "published": now_ist_str(),
                "link": NDMA_SACHET_RSS_URL,
            }
        ]
        active_flags = ["Simulated: Deep Depression Watch"]
    else:
        label = "SIMULATED DRILL — Severe Cyclonic Storm Approaching Mumbai"
        peak_wind = 108.0
        peak_gust = 136.0
        min_pressure = 978.0
        peak_rain = 46.0
        peak_wave = 6.2
        cur_wind = 86.0
        cur_gust = 112.0
        cur_pressure = 986.5
        cur_dp3 = -4.6
        cur_dp24 = -18.5
        cur_rain = 28.5
        cur_wave = 4.9
        cur_swell = 3.8
        prob_map = {
            "0-24h": "HIGH",
            "24-48h": "HIGH",
            "48-72h": "MODERATE",
            "72-96h": "LOW",
            "96-120h": "NIL",
            "120-144h": "NIL",
            "144-168h": "NIL",
        }
        as_text = (
            "[SIMULATED DRILL] Severe Cyclonic Storm 'DRILL-ALPHA' over East-Central Arabian Sea "
            "approx. 190 km west-southwest of Mumbai (Colaba) moving north-northeast at 14 km/h. "
            "Expected gale winds 90–110 km/h gusting to 135 km/h near Mumbai coastal belt during landfall window "
            "in next 18–24 hours with heavy to very heavy rainfall and tidal storm surge of 1.2–1.8 m."
        )
        sachet_alerts = [
            {
                "message": "[SIMULATED DRILL] RED ALERT — Severe Cyclonic Storm Warning for Mumbai City, Mumbai Suburban, Thane & Raigad. Suspend coastal/marine activity and follow BMC evacuation orders.",
                "published": now_ist_str(),
                "link": NDMA_SACHET_RSS_URL,
            },
            {
                "message": "[SIMULATED DRILL] Storm Surge & High Wave Alert (4.5–6.2 m) along Worli, Juhu, Versova, Colaba & Marve beaches.",
                "published": now_ist_str(),
                "link": NDMA_SACHET_RSS_URL,
            },
        ]
        active_flags = ["Simulated: Hourly Bulletin", "Simulated: Storm Surge Guidance", "Simulated: Heavy Rainfall"]

    # Bell-curve storm envelope peaking around +20 hours
    env = np.exp(-0.5 * ((t - 20.0) / 13.0) ** 2)
    wind_series = np.round(cur_wind * 0.45 + (peak_wind - cur_wind * 0.45) * env, 1)
    gust_series = np.round(wind_series * (peak_gust / peak_wind), 1)
    pressure_series = np.round(1009.0 - (1009.0 - min_pressure) * env, 1)
    rain_series = np.round(np.maximum(0.5, peak_rain * env * (0.85 + 0.15 * np.sin(t * 0.7))), 1)
    wave_series = np.round(1.6 + (peak_wave - 1.6) * env, 2)
    swell_series = np.round(wave_series * 0.74, 2)

    hourly_df = pd.DataFrame(
        {
            "time": hours,
            "temp_c": np.round(27.5 - 2.2 * env, 1),
            "humidity_pct": np.round(78 + 18 * env, 0),
            "precip_mm": rain_series,
            "pressure_hpa": pressure_series,
            "wind_kmh": wind_series,
            "gust_kmh": gust_series,
            "wind_dir_deg": np.round((225 + t * 2.5) % 360, 0),
            "cloud_pct": np.round(72 + 28 * env, 0),
        }
    )

    marine_df = pd.DataFrame(
        {
            "time": hours,
            "wave_height_m": wave_series,
            "swell_height_m": swell_series,
            "wave_period_s": np.round(8.5 + 4.5 * env, 1),
        }
    )

    stations_data: Dict[str, Any] = {}
    hourly_frames: Dict[str, pd.DataFrame] = {}
    for key, st in MUMBAI_STATIONS.items():
        offset = 1.12 if key == "offshore" else (1.05 if key == "colaba" else 1.0)
        p_off = -1.8 if key == "offshore" else (-0.8 if key == "colaba" else 0.0)
        stations_data[key] = {
            "code": st.code,
            "name": st.name,
            "label": st.label,
            "lat": st.lat,
            "lon": st.lon,
            "temp_c": 26.2 if key == "colaba" else 26.8,
            "feels_like_c": 29.0,
            "humidity_pct": 92.0,
            "precip_mm": round(cur_rain * (1.1 if key == "colaba" else 1.0), 1),
            "pressure_hpa": round(cur_pressure + p_off, 1),
            "pressure_drop_3h": round(cur_dp3 * offset, 2),
            "pressure_drop_24h": round(cur_dp24 * offset, 2),
            "wind_kmh": round(cur_wind * offset, 1),
            "gust_kmh": round(cur_gust * offset, 1),
            "wind_dir_deg": 238.0,
            "cloud_pct": 96.0,
            "observed_at": f"SIMULATED DRILL ({now_ist_str()})",
        }
        df_s = hourly_df.copy()
        df_s["wind_kmh"] = np.round(df_s["wind_kmh"] * offset, 1)
        df_s["gust_kmh"] = np.round(df_s["gust_kmh"] * offset, 1)
        df_s["pressure_hpa"] = np.round(df_s["pressure_hpa"] + p_off, 1)
        hourly_frames[key] = df_s

    return {
        "mode": scenario_key.upper(),
        "mode_label": label,
        "is_simulated": True,
        "fetched_at_ist": now_ist_str(),
        "rsmc": {
            "source": "IMD RSMC New Delhi (SIMULATED DRILL)",
            "source_url": RSMC_HOME_URL,
            "status": "SIMULATED_DRILL",
            "fetched_at_ist": now_ist_str(),
            "active_cyclone": True,
            "active_flags": active_flags,
            "outlook_title": label,
            "outlook_issued": now_ist_str(),
            "outlook_pdf_url": RSMC_HOME_URL,
            "national_bulletin_url": RSMC_HOME_URL,
            "track_pdf_url": "",
            "arabian_sea_summary": as_text,
            "bay_of_bengal_summary": "[SIMULATED DRILL] No overriding Bay of Bengal impact on Mumbai.",
            "cyclogenesis_168h": prob_map,
            "rmc_mumbai_url": RMC_MUMBAI_URL,
            "cyclone_info_url": IMD_CYCLONE_INFO_URL,
            "error": None,
        },
        "sachet": {
            "source": "NDMA SACHET CAP Feed (SIMULATED DRILL)",
            "source_url": NDMA_SACHET_RSS_URL,
            "status": "SIMULATED_DRILL",
            "fetched_at_ist": now_ist_str(),
            "total_national_alerts": len(sachet_alerts),
            "mumbai_maharashtra_alerts": sachet_alerts,
            "sample_national_alerts": sachet_alerts,
            "error": None,
        },
        "stations": stations_data,
        "hourly_weather": hourly_frames,
        "marine": {
            "status": "SIMULATED_DRILL",
            "error": None,
            "current": {
                "wave_height_m": cur_wave,
                "swell_height_m": cur_swell,
                "wave_period_s": 12.2,
                "wave_dir_deg": 240.0,
                "observed_at": f"SIMULATED DRILL ({now_ist_str()})",
            },
            "hourly": marine_df,
            "source_url": OPEN_METEO_MARINE_URL,
        },
        "source_status": {
            "IMD RSMC New Delhi": "SIMULATED_DRILL",
            "NDMA SACHET CAP": "SIMULATED_DRILL",
            "Open-Meteo Weather": "SIMULATED_DRILL",
            "Open-Meteo Marine": "SIMULATED_DRILL",
        },
        "weather_error": None,
    }
