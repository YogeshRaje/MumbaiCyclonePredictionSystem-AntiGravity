"""Central configuration for the Mumbai Cyclone Prediction Agentic AI app."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# ── Gemini Credentials (always loaded from .env) ─────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL_ID: str = os.getenv("GEMINI_MODEL_ID", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

# Fallback chain used ONLY if the configured model returns 404/deprecated/unavailable
GEMINI_FALLBACK_MODELS: List[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3-flash-preview",
]

# ── Official Live Data Endpoints ─────────────────────────────────────────────
RSMC_HOME_URL = "https://rsmcnewdelhi.imd.gov.in/index.php?lang=en"
RSMC_BASE_URL = "https://rsmcnewdelhi.imd.gov.in/"
RMC_MUMBAI_URL = "https://mausam.imd.gov.in/mumbai/"
IMD_CYCLONE_INFO_URL = "https://mausam.imd.gov.in/responsive/cycloneinformation.php"
NDMA_SACHET_RSS_URL = "https://sachet.ndma.gov.in/cap_public_website/rss/rss_india.xml"
OPEN_METEO_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"

# ── IMD Mumbai Official Station Coordinates ──────────────────────────────────
@dataclass(frozen=True)
class Station:
    code: str
    name: str
    label: str
    lat: float
    lon: float
    elevation_m: float


MUMBAI_STATIONS: Dict[str, Station] = {
    "santacruz": Station(
        code="43003",
        name="Mumbai / Santacruz",
        label="IMD Santacruz (43003)",
        lat=19.1197,
        lon=72.8464,
        elevation_m=14.0,
    ),
    "colaba": Station(
        code="43057",
        name="Mumbai / Colaba",
        label="IMD Colaba (43057)",
        lat=18.8998,
        lon=72.8147,
        elevation_m=11.0,
    ),
    "offshore": Station(
        code="AS-BUOY",
        name="Arabian Sea Offshore (Mumbai Coast)",
        label="Offshore Buoy (~55 km W)",
        lat=18.96,
        lon=72.28,
        elevation_m=0.0,
    ),
}

# ── Key Mumbai Coastal & Flood-Prone Wards ───────────────────────────────────
MUMBAI_WARDS: List[Dict[str, object]] = [
    {"ward": "A", "name": "Colaba / Cuffe Parade / Fort", "lat": 18.9067, "lon": 72.8147, "coastal_exposure": 0.95, "drainage_risk": 0.72, "elevation_m": 4.2, "shelter_hub": "Municipal School, Colaba / Cooperage Ground"},
    {"ward": "C/D", "name": "Marine Drive / Girgaon / Malabar Hill", "lat": 18.9543, "lon": 72.8120, "coastal_exposure": 0.90, "drainage_risk": 0.65, "elevation_m": 5.5, "shelter_hub": "Wilson College Hall / Girgaon Municipal Center"},
    {"ward": "G/S", "name": "Worli / Prabhadevi / Lower Parel", "lat": 19.0176, "lon": 72.8181, "coastal_exposure": 0.92, "drainage_risk": 0.85, "elevation_m": 3.8, "shelter_hub": "NSCI Dome Staging / Worli Municipal School"},
    {"ward": "G/N", "name": "Dadar / Mahim / Matunga", "lat": 19.0270, "lon": 72.8402, "coastal_exposure": 0.80, "drainage_risk": 0.88, "elevation_m": 3.5, "shelter_hub": "Shivaji Park Relief Center / Mahim BMC School"},
    {"ward": "H/W", "name": "Bandra West / Khar / Santacruz West", "lat": 19.0596, "lon": 72.8295, "coastal_exposure": 0.88, "drainage_risk": 0.76, "elevation_m": 4.8, "shelter_hub": "Bandra Reclamation Transit / BMC School H/W"},
    {"ward": "K/W", "name": "Juhu / Versova / Andheri West", "lat": 19.1075, "lon": 72.8263, "coastal_exposure": 0.96, "drainage_risk": 0.84, "elevation_m": 3.2, "shelter_hub": "Andheri Sports Complex / Versova Koliwada Center"},
    {"ward": "P/N", "name": "Malad West / Marve / Aksa", "lat": 19.1860, "lon": 72.8130, "coastal_exposure": 0.91, "drainage_risk": 0.80, "elevation_m": 3.6, "shelter_hub": "Malad Municipal School / Chincholi Staging"},
    {"ward": "R/N", "name": "Borivali / Gorai / Dahisar", "lat": 19.2307, "lon": 72.8190, "coastal_exposure": 0.82, "drainage_risk": 0.74, "elevation_m": 5.0, "shelter_hub": "Gorai Relief Camp / Borivali Sports Center"},
    {"ward": "F/N", "name": "Sion / Wadala / Hindmata", "lat": 19.0390, "lon": 72.8619, "coastal_exposure": 0.55, "drainage_risk": 0.95, "elevation_m": 2.9, "shelter_hub": "Sion BMC Hospital Staging / Wadala Truck Terminus"},
    {"ward": "L", "name": "Kurla / Chunabhatti / Saki Naka", "lat": 19.0726, "lon": 72.8845, "coastal_exposure": 0.42, "drainage_risk": 0.94, "elevation_m": 3.4, "shelter_hub": "Kurla BKC MMRDA Staging / Nehru Nagar School"},
    {"ward": "M/E", "name": "Chembur / Mankhurd / Trombay", "lat": 19.0434, "lon": 72.9200, "coastal_exposure": 0.78, "drainage_risk": 0.82, "elevation_m": 4.0, "shelter_hub": "Trombay Coastal Camp / Chembur Gymkhana"},
    {"ward": "E", "name": "Byculla / Mazgaon / Dockyard", "lat": 18.9750, "lon": 72.8420, "coastal_exposure": 0.76, "drainage_risk": 0.79, "elevation_m": 4.1, "shelter_hub": "Mazgaon Port Relief Center / Byculla BMC School"},
]

# ── Emergency Contacts (Mumbai & National) ───────────────────────────────────
EMERGENCY_CONTACTS: List[Dict[str, str]] = [
    {"agency": "BMC Disaster Control Room", "number": "1916", "role": "24x7 Mumbai civic, waterlogging, tree fall & shelter helpline"},
    {"agency": "National Emergency Response", "number": "112", "role": "Police, Fire & Ambulance unified dispatch"},
    {"agency": "Maharashtra State EOC", "number": "1070", "role": "State Disaster Management Authority control room"},
    {"agency": "Mumbai Suburban District EOC", "number": "1077", "role": "Collectorate emergency & evacuation coordination"},
    {"agency": "Ambulance / Medical", "number": "108", "role": "Emergency medical services across Maharashtra"},
    {"agency": "Indian Coast Guard (SAR)", "number": "1554", "role": "Maritime & fisherfolk distress rescue"},
    {"agency": "Mumbai Fire Brigade", "number": "101", "role": "Fire, collapsed structures & rescue"},
    {"agency": "Mumbai Police", "number": "100", "role": "Law & order, coastal closures, traffic diversions"},
]

# ── Official IMD Tropical Cyclone Intensity Scale (km/h sustained) ───────────
IMD_INTENSITY_SCALE = [
    {"code": "LPA", "name": "Low Pressure / Calm", "min_kmh": 0, "max_kmh": 30, "color": "#10b981"},
    {"code": "D", "name": "Depression", "min_kmh": 31, "max_kmh": 49, "color": "#3b82f6"},
    {"code": "DD", "name": "Deep Depression", "min_kmh": 50, "max_kmh": 61, "color": "#6366f1"},
    {"code": "CS", "name": "Cyclonic Storm", "min_kmh": 62, "max_kmh": 88, "color": "#f59e0b"},
    {"code": "SCS", "name": "Severe Cyclonic Storm", "min_kmh": 89, "max_kmh": 117, "color": "#f97316"},
    {"code": "VSCS", "name": "Very Severe Cyclonic Storm", "min_kmh": 118, "max_kmh": 165, "color": "#ef4444"},
    {"code": "ESCS", "name": "Extremely Severe Cyclonic Storm", "min_kmh": 166, "max_kmh": 220, "color": "#dc2626"},
    {"code": "SuCS", "name": "Super Cyclonic Storm", "min_kmh": 221, "max_kmh": 999, "color": "#991b1b"},
]

# ── Strict Two-Agent Registry ────────────────────────────────────────────────
ALLOWED_ROLES = ("citizen", "govt")

# ── Guardrail & Operational Limits ───────────────────────────────────────────
MAX_INPUT_CHARS = 1200
CACHE_TTL_SECONDS = 300  # 5 minutes for live telemetry
REQUEST_TIMEOUT_SECONDS = 12
IST_OFFSET_HOURS = 5.5
