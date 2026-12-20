# Mumbai Cyclone Prediction & Agentic AI Dashboard

A Python + Streamlit web application for real-time cyclone monitoring, coastal ward risk scoring, and guardrailed LLM assistance tailored specifically for **Mumbai**.

## Key Features
- **Live Data Ingestion (`data_service.py`)**
  - **IMD RSMC New Delhi** (`rsmcnewdelhi.imd.gov.in`): live cyclone product flags + parsed **Tropical Weather Outlook PDF** (Arabian Sea, Bay of Bengal, and 168-hour cyclogenesis probability buckets).
  - **NDMA SACHET CAP Feed**: live national disaster alert stream filtered for Mumbai, Maharashtra, Konkan, and coastal hazards.
  - **Open-Meteo Weather & Marine APIs**: real-time + 72-hour hourly wind, gusts, MSL pressure, pressure tendency, rainfall, wave height, and swell for **IMD Santacruz (43003)**, **IMD Colaba (43057)**, and an **Arabian Sea Offshore point**.
  - **Explicitly Watermarked Drill Modes**: *Depression Watch* and *Severe Cyclone* synthetic scenarios for training/demo testing (never confused with live IMD warnings).
  - *(Note: IMD's direct JSON endpoint `city.imd.gov.in/api/cityweather.php` requires static IP whitelisting, so Open-Meteo provides station-coordinate telemetry alongside live IMD RSMC bulletins.)*
- **Strict Two-Agent Architecture (`agents.py`)**
  1. **Citizen Safety Agent** (`role="citizen"`): plain-language safety guidance, household preparedness checklist, coastal/commute advisory, ward shelter hubs, emergency contacts (`1916`, `112`, `108`, `1554`), and English/Hindi/Marathi responses.
  2. **Govt Official Command Agent** (`role="govt"`): ICS/NDMA executive SITREPs, priority ward staging matrix, agency operational triggers (BMC, NDRF, Coast Guard, Port/Rail/Airport), and calm public SMS drafts.
- **Deterministic Risk Engine (`risk_engine.py`)**
  - Composite 0–100 Mumbai Cyclone Risk Index, IMD wind classification (`LPA` → `SuCS`), 4-stage warning proxy, storm-surge estimate, 72-hour forecast curve, and 12-ward exposure ranking.
- **Input & Output Guardrails (`guardrails.py`)**
  - **Input**: length cap, prompt-injection/secret-extraction blocker, PII redaction (phone, email, Aadhaar-like ID, PAN), Mumbai weather/cyclone scope filter, and life-safety distress escalation (`112`/`1916`/`108`).
  - **Output**: official-override blocker (no unauthorized IMD/BMC "all clear"), anti-panic sanitizer, API secret leak scrubber, numerical plausibility checks, mandatory official-source / drill-watermark attribution, and live session audit log.
- **Dashboard (`app.py`)**
  - Maritime dark command-center UI with interactive **PyDeck** Mumbai ward exposure map, **Altair** 72-hour wind/pressure/rain/wave charts, downloadable ward CSV snapshot, and role-switched AI chat.

## Setup & Run

1. Verify `.env` contains:
   ```env
   GEMINI_API_KEY=<your-key>
   GEMINI_MODEL_ID=gemini-2.5-flash
   ```
   > **Note:** If Google Gemini reports `gemini-2.5-flash` as unavailable/deprecated (HTTP 404) for a new API key, `GeminiEngine` automatically falls back to `gemini-3.5-flash-lite` (or the next available model in `GEMINI_FALLBACK_MODELS`) and shows both configured and active models in the sidebar.

2. Install dependencies (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```

3. Run the verification suite:
   ```powershell
   python tests_smoke.py
   ```

4. Launch the Streamlit web app:
   ```powershell
   streamlit run app.py
   ```
   Open the local URL printed by Streamlit (typically `http://localhost:8501`).

## Disclaimer
This application provides **decision-support and preparedness guidance only**. Statutory cyclone warnings, marine advisories, and evacuation orders are issued exclusively by the **India Meteorological Department (IMD / RSMC New Delhi)**, **NDMA**, and **BMC Disaster Control Room (1916)**.
