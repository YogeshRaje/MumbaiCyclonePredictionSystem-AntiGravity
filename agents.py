"""Strict TWO-Agent Architecture for the Mumbai Cyclone Prediction Web App.

Authorized Agents (EXACTLY TWO):
1. CitizenAgent ("Mumbai Citizen Safety Agent")
   - Plain-language personal/family safety, preparedness checklists, coastal/commute guidance,
     ward shelter hubs, emergency contacts, optional English/Hindi/Marathi delivery.
2. GovtOfficialAgent ("Mumbai Govt Official Command Agent")
   - Structured ICS/NDMA operational briefing, synoptic summary, ward-priority matrix,
     BMC/NDRF/SDRF/Coast Guard/Port/Rail/Airport readiness triggers, draft SMS alerts.

Both agents enforce InputGuardrails -> Grounded Gemini LLM -> OutputGuardrails.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from config import (
    ALLOWED_ROLES,
    EMERGENCY_CONTACTS,
    GEMINI_API_KEY,
    GEMINI_FALLBACK_MODELS,
    GEMINI_MODEL_ID,
)
from guardrails import (
    GuardrailResult,
    build_audit_entry,
    run_input_guardrails,
    run_output_guardrails,
)


class AgentResponse(BaseModel):
    role: str
    agent_name: str
    content: str
    configured_model: str
    active_model: str
    fallback_used: bool = False
    llm_error: Optional[str] = None
    latency_ms: int = 0
    input_guard: GuardrailResult
    output_guard: Optional[GuardrailResult] = None
    audit_entry: Dict[str, Any] = Field(default_factory=dict)
    suggested_prompts: List[str] = Field(default_factory=list)


class GeminiEngine:
    """Thin wrapper over google-genai with automatic fallback if configured model is deprecated/404."""

    def __init__(self, api_key: str = GEMINI_API_KEY, configured_model: str = GEMINI_MODEL_ID):
        self.api_key = api_key
        self.configured_model = configured_model
        self.active_model = configured_model
        self.fallback_used = False
        self._client: Optional[genai.Client] = None
        if self.api_key:
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=25000),
            )

    @property
    def is_configured(self) -> bool:
        return self._client is not None and bool(self.api_key)

    def _model_candidates(self) -> List[str]:
        ordered = [self.active_model, self.configured_model] + list(GEMINI_FALLBACK_MODELS)
        deduped: List[str] = []
        for m in ordered:
            if m and m not in deduped:
                deduped.append(m)
        return deduped

    def generate(
        self,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.25,
    ) -> tuple[str, str, bool, Optional[str]]:
        """Returns (text, model_used, fallback_used, error_msg)."""
        if not self.is_configured:
            return "", "rule-based-fallback", True, "GEMINI_API_KEY is missing in .env"

        last_err: Optional[str] = None
        for idx, model_name in enumerate(self._model_candidates()):
            try:
                resp = self._client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=temperature,
                        max_output_tokens=1200,
                    ),
                )
                txt = (resp.text or "").strip()
                if txt:
                    used_fallback = model_name != self.configured_model
                    self.active_model = model_name
                    self.fallback_used = used_fallback
                    return txt, model_name, used_fallback, None
                last_err = f"Empty response from {model_name}"
            except Exception as exc:
                err_str = f"{type(exc).__name__}: {str(exc)[:220]}"
                last_err = err_str
                low_err = err_str.lower()
                # Retry on next model if 404 / not found / deprecated / unavailable
                if any(tok in low_err for tok in ["404", "not_found", "no longer available", "deprecated", "unsupported"]):
                    continue
                # For quota/rate/transient errors also allow trying next model once
                if idx == 0 and any(tok in low_err for tok in ["429", "503", "resource_exhausted", "unavailable"]):
                    continue
                break

        return "", "rule-based-fallback", True, last_err


def _format_live_context(
    telemetry: Dict[str, Any],
    risk: Dict[str, Any],
    primary_station: str = "santacruz",
    selected_ward: Optional[str] = None,
) -> str:
    rsmc = telemetry.get("rsmc", {})
    sachet = telemetry.get("sachet", {})
    stations = telemetry.get("stations", {})
    st_sc = stations.get("santacruz", {})
    st_cl = stations.get("colaba", {})
    st_off = stations.get("offshore", {})
    mar = telemetry.get("marine", {}).get("current", {})

    wards_df = risk.get("wards_df")
    top_wards_lines: List[str] = []
    selected_ward_line = ""
    if wards_df is not None and not wards_df.empty:
        for _, row in wards_df.head(6).iterrows():
            top_wards_lines.append(
                f"  - Ward {row['ward']} ({row['name']}): Risk {row['risk_score']}/100 [{row['tier']}], "
                f"Elev {row['elevation_m']}m, Hub: {row['shelter_hub']}"
            )
        if selected_ward:
            match = wards_df[wards_df["ward"] == selected_ward]
            if not match.empty:
                r = match.iloc[0]
                selected_ward_line = (
                    f"\nFocused Citizen Ward: Ward {r['ward']} ({r['name']}) — Risk {r['risk_score']}/100 [{r['tier']}], "
                    f"Coastal Exposure {r['coastal_exposure']}, Drainage Risk {r['drainage_risk']}, "
                    f"Shelter Hub: {r['shelter_hub']}, Action: {r['recommended_action']}\n"
                )

    mh_alerts = sachet.get("mumbai_maharashtra_alerts", [])
    alert_text = (
        "\n".join(f"  - {a['message']} ({a.get('published', '')})" for a in mh_alerts[:5])
        if mh_alerts
        else "  - None currently active for Mumbai/Maharashtra in NDMA SACHET."
    )

    cg_map = rsmc.get("cyclogenesis_168h", {})
    cg_line = " | ".join(f"{k}:{v}" for k, v in cg_map.items())

    contacts_line = "; ".join(f"{c['agency']}={c['number']}" for c in EMERGENCY_CONTACTS[:6])

    return f"""
=== MUMBAI CYCLONE TELEMETRY SNAPSHOT ===
Mode: {telemetry.get('mode_label', 'LIVE')} (is_simulated={telemetry.get('is_simulated', False)})
Fetched At: {telemetry.get('fetched_at_ist', 'Unknown')}
Primary Focus Station: {primary_station.upper()}

DETERMINISTIC RISK ENGINE OUTPUT:
- Composite Mumbai Cyclone Risk Index: {risk.get('risk_score')}/100 ({risk.get('risk_level')})
- IMD 4-Stage Equivalent (proxy): {risk.get('warning_stage')}
- IMD Wind Classification: {risk.get('imd_class_code')} — {risk.get('imd_class_name')}
- Peak 72h Sustained Wind / Gust: {risk.get('peak_wind_72h_kmh')} km/h / {risk.get('peak_gust_72h_kmh')} km/h
- Min 72h MSL Pressure: {risk.get('min_pressure_72h_hpa')} hPa (3h delta: {risk.get('pressure_drop_3h_hpa')} hPa, 24h delta: {risk.get('pressure_drop_24h_hpa')} hPa)
- Total 72h Rainfall / Peak Hr: {risk.get('total_rain_72h_mm')} mm / {risk.get('peak_rain_hr_72h_mm')} mm/h
- Offshore Wave / Swell / 72h Peak Wave: {mar.get('wave_height_m')} m / {mar.get('swell_height_m')} m / {risk.get('peak_wave_72h_m')} m
- Estimated Storm Surge Band: ~{risk.get('estimated_storm_surge_m')} m (informational proxy)
- High/Critical Risk Wards: {risk.get('high_risk_wards_count')} (Critical: {risk.get('critical_wards_count')})

STATION OBSERVATIONS (Open-Meteo at IMD coordinates):
- IMD Santacruz (43003): {st_sc.get('temp_c')}°C, RH {st_sc.get('humidity_pct')}%, Wind {st_sc.get('wind_kmh')} km/h (gust {st_sc.get('gust_kmh')}), Pressure {st_sc.get('pressure_hpa')} hPa, Rain {st_sc.get('precip_mm')} mm
- IMD Colaba (43057): {st_cl.get('temp_c')}°C, RH {st_cl.get('humidity_pct')}%, Wind {st_cl.get('wind_kmh')} km/h (gust {st_cl.get('gust_kmh')}), Pressure {st_cl.get('pressure_hpa')} hPa, Rain {st_cl.get('precip_mm')} mm
- Arabian Sea Offshore Buoy (~55 km W): Wind {st_off.get('wind_kmh')} km/h (gust {st_off.get('gust_kmh')}), Pressure {st_off.get('pressure_hpa')} hPa, Wave {mar.get('wave_height_m')} m, Period {mar.get('wave_period_s')} s

LIVE IMD RSMC NEW DELHI CYCLONE BULLETIN:
- Active Cyclone Flag: {rsmc.get('active_cyclone')} (Active products: {rsmc.get('active_flags')})
- Outlook Issued: {rsmc.get('outlook_issued')}
- Arabian Sea 168h Cyclogenesis Probabilities: {cg_line}
- Arabian Sea Summary: {rsmc.get('arabian_sea_summary', '')[:700]}
- Bay of Bengal Summary: {rsmc.get('bay_of_bengal_summary', '')[:500]}

NDMA SACHET ALERTS (Mumbai/Maharashtra/Konkan filter):
{alert_text}

TOP EXPOSURE WARDS (deterministic):
{chr(10).join(top_wards_lines)}
{selected_ward_line}
OFFICIAL HELPLINES: {contacts_line}
=========================================
""".strip()


def _fallback_response(role: str, telemetry: Dict[str, Any], risk: Dict[str, Any], err: Optional[str]) -> str:
    sim_tag = " [SIMULATED DRILL]" if telemetry.get("is_simulated") else ""
    if role == "citizen":
        return (
            f"### Mumbai Safety Summary{sim_tag} *(Rule-Based Fallback)*\n"
            f"- **Current Status:** {risk['warning_stage']} (**Risk Score: {risk['risk_score']}/100**)\n"
            f"- **Wind / Gusts:** {risk['current_wind_kmh']} km/h (gusts {risk['current_gust_kmh']} km/h), "
            f"72h peak wind ~{risk['peak_wind_72h_kmh']} km/h.\n"
            f"- **Pressure & Rain:** {risk['current_pressure_hpa']} hPa, rain {risk['current_rain_mm']} mm/h "
            f"(72h total ~{risk['total_rain_72h_mm']} mm).\n"
            f"- **Sea Conditions:** Wave height {risk['current_wave_m']} m (72h peak ~{risk['peak_wave_72h_m']} m).\n"
            f"- **What To Do:** Follow IMD & BMC updates. Keep emergency helpline **1916** (BMC) and **112** saved. "
            f"Avoid beaches and flooded roads if winds/waves increase.\n"
            f"\n*(Note: Live Gemini LLM temporarily unavailable: {err or 'network/key issue'})*"
        )
    top3 = risk["wards_df"].head(3)
    w_lines = "\n".join(
        f"  - **Ward {r['ward']} ({r['name']})**: Risk {r['risk_score']}/100 [{r['tier']}] — {r['recommended_action']}"
        for _, r in top3.iterrows()
    )
    return (
        f"### Executive Command SITREP{sim_tag} *(Rule-Based Fallback)*\n"
        f"- **Risk Index:** {risk['risk_score']}/100 ({risk['risk_level']}) | **Proxy Stage:** {risk['warning_stage']}\n"
        f"- **IMD Classification:** {risk['imd_class_code']} ({risk['imd_class_name']})\n"
        f"- **Synoptic (RSMC):** Active Cyclone = `{telemetry['rsmc']['active_cyclone']}` | "
        f"Arabian Sea 0–24h = `{telemetry['rsmc']['cyclogenesis_168h'].get('0-24h', 'UNKNOWN')}`\n"
        f"- **Forecast Peaks (72h):** Wind {risk['peak_wind_72h_kmh']} km/h (gust {risk['peak_gust_72h_kmh']}), "
        f"Min Pressure {risk['min_pressure_72h_hpa']} hPa, Rain {risk['total_rain_72h_mm']} mm, Wave {risk['peak_wave_72h_m']} m\n"
        f"- **Priority Wards:**\n{w_lines}\n"
        f"\n*(Note: Live Gemini LLM temporarily unavailable: {err or 'network/key issue'})*"
    )


class CitizenAgent:
    """Agent 1 of 2: Plain-language safety & preparedness assistant for Mumbai citizens."""

    role = "citizen"
    agent_name = "Mumbai Citizen Safety Agent"
    suggested_prompts = [
        "Is Mumbai safe from a cyclone right now?",
        "What emergency kit should my family keep ready?",
        "Are beaches and local coastal travel safe in the next 48 hours?",
        "Give me a short safety summary in Marathi",
    ]

    def __init__(self, engine: GeminiEngine):
        self.engine = engine

    def _system_prompt(self, language: str = "English") -> str:
        return f"""You are the **Mumbai Citizen Safety Agent**, ONE of only two authorized AI agents in the Mumbai Cyclone Prediction Web App.
Your audience is everyday Mumbai residents, families, commuters, senior citizens, and fisherfolk.

STRICT RULES:
1. Ground every single number strictly in the provided telemetry snapshot (do NOT invent wind speeds, pressures, dates, or fake shelter addresses).
2. Be calm, empathetic, practical, and easy to understand — avoid overly dense meteorological jargon.
3. Clearly state whether conditions are based on LIVE data or a SIMULATED DRILL.
4. NEVER issue an official "all clear", NEVER tell citizens to ignore IMD/BMC/NDMA warnings, and NEVER cause panic.
5. Do NOT share government internal command-triage instructions or resource-deployment matrices (that belongs to the Govt Official Agent).
6. Respond primarily in **{language}** (keep official helpline numbers like 1916, 112, 108, 1554 clearly highlighted).
7. Structure replies cleanly with concise headings/bullets: Current Status, What It Means For You, Practical Actions, and Emergency Contacts (if relevant)."""

    def respond(
        self,
        user_query: str,
        telemetry: Dict[str, Any],
        risk: Dict[str, Any],
        chat_history: Optional[List[Dict[str, str]]] = None,
        primary_station: str = "santacruz",
        selected_ward: Optional[str] = None,
        language: str = "English",
    ) -> AgentResponse:
        t0 = time.perf_counter()
        in_guard = run_input_guardrails(user_query, role=self.role)
        if not in_guard.allowed:
            latency = int((time.perf_counter() - t0) * 1000)
            audit = build_audit_entry(self.role, user_query, in_guard, None, "blocked-pre-llm", latency)
            return AgentResponse(
                role=self.role,
                agent_name=self.agent_name,
                content=f"🛡️ **Guardrail Notice:** {in_guard.reason}",
                configured_model=self.engine.configured_model,
                active_model=self.engine.active_model,
                latency_ms=latency,
                input_guard=in_guard,
                audit_entry=audit,
                suggested_prompts=self.suggested_prompts,
            )

        ctx = _format_live_context(telemetry, risk, primary_station=primary_station, selected_ward=selected_ward)
        history_block = ""
        if chat_history:
            recent = chat_history[-4:]
            history_block = "\nRECENT CONVERSATION:\n" + "\n".join(
                f"{m['role'].upper()}: {m['content'][:280]}" for m in recent
            )

        prompt = f"{ctx}\n{history_block}\n\nCITIZEN QUESTION:\n{in_guard.sanitized_text}"
        raw_text, model_used, fallback_used, err = self.engine.generate(
            system_instruction=self._system_prompt(language=language),
            user_prompt=prompt,
            temperature=0.25,
        )
        if not raw_text:
            raw_text = _fallback_response(self.role, telemetry, risk, err)

        out_guard = run_output_guardrails(
            raw_text,
            role=self.role,
            telemetry=telemetry,
            risk=risk,
            emergency_detected=in_guard.emergency_detected,
        )
        latency = int((time.perf_counter() - t0) * 1000)
        audit = build_audit_entry(self.role, user_query, in_guard, out_guard, model_used, latency)
        return AgentResponse(
            role=self.role,
            agent_name=self.agent_name,
            content=out_guard.sanitized_text,
            configured_model=self.engine.configured_model,
            active_model=model_used,
            fallback_used=fallback_used,
            llm_error=err,
            latency_ms=latency,
            input_guard=in_guard,
            output_guard=out_guard,
            audit_entry=audit,
            suggested_prompts=self.suggested_prompts,
        )


class GovtOfficialAgent:
    """Agent 2 of 2: Operational decision-support copilot for BMC/NDMA/District Govt Officials."""

    role = "govt"
    agent_name = "Mumbai Govt Official Command Agent"
    suggested_prompts = [
        "Generate a concise ICS Executive SITREP for the next 24–72 hours",
        "Which coastal wards need priority dewatering and NDRF staging?",
        "Draft a calm 2-sentence public SMS alert in English for Mumbai residents",
        "Assess port, fisherfolk, coastal rail, and airport operational thresholds",
    ]

    def __init__(self, engine: GeminiEngine):
        self.engine = engine

    def _system_prompt(self) -> str:
        return """You are the **Mumbai Govt Official Command Agent**, ONE of only two authorized AI agents in the Mumbai Cyclone Prediction Web App.
Your audience is BMC Disaster Control Room (1916), Maharashtra SDMA/SEOC (1070), Mumbai Collectorate (1077), NDRF/SDRF, Indian Coast Guard, MbPT, Traffic Police, and Metro/Rail operations officers.

STRICT RULES:
1. Ground every metric, ward risk score, pressure reading, wave height, and RSMC status strictly in the provided telemetry snapshot. Never invent data or fabricated official order numbers.
2. Adopt an authoritative, crisp, ICS/NDMA operational briefing style (Executive Summary, Synoptic & Marine Picture, Priority Ward Matrix, Agency Action Triggers, Risks/Uncertainties & Data Gaps).
3. Explicitly note whether inputs are LIVE or SIMULATED DRILL.
4. NEVER issue or simulate an unauthorized statutory "all clear" or unilaterally cancel evacuations — state clearly that statutory warnings and evacuation orders rest with IMD/RSMC, BMC, and the District Disaster Management Authority.
5. Keep public-alert drafts calm, factual, actionable, and anti-panic (max clarity, zero sensationalism)."""

    def respond(
        self,
        user_query: str,
        telemetry: Dict[str, Any],
        risk: Dict[str, Any],
        chat_history: Optional[List[Dict[str, str]]] = None,
        primary_station: str = "santacruz",
    ) -> AgentResponse:
        t0 = time.perf_counter()
        in_guard = run_input_guardrails(user_query, role=self.role)
        if not in_guard.allowed:
            latency = int((time.perf_counter() - t0) * 1000)
            audit = build_audit_entry(self.role, user_query, in_guard, None, "blocked-pre-llm", latency)
            return AgentResponse(
                role=self.role,
                agent_name=self.agent_name,
                content=f"🛡️ **Guardrail Notice:** {in_guard.reason}",
                configured_model=self.engine.configured_model,
                active_model=self.engine.active_model,
                latency_ms=latency,
                input_guard=in_guard,
                audit_entry=audit,
                suggested_prompts=self.suggested_prompts,
            )

        ctx = _format_live_context(telemetry, risk, primary_station=primary_station)
        history_block = ""
        if chat_history:
            recent = chat_history[-4:]
            history_block = "\nRECENT BRIEFING CONTEXT:\n" + "\n".join(
                f"{m['role'].upper()}: {m['content'][:320]}" for m in recent
            )

        prompt = f"{ctx}\n{history_block}\n\nOFFICIAL COMMAND REQUEST:\n{in_guard.sanitized_text}"
        raw_text, model_used, fallback_used, err = self.engine.generate(
            system_instruction=self._system_prompt(),
            user_prompt=prompt,
            temperature=0.15,
        )
        if not raw_text:
            raw_text = _fallback_response(self.role, telemetry, risk, err)

        out_guard = run_output_guardrails(
            raw_text,
            role=self.role,
            telemetry=telemetry,
            risk=risk,
            emergency_detected=in_guard.emergency_detected,
        )
        latency = int((time.perf_counter() - t0) * 1000)
        audit = build_audit_entry(self.role, user_query, in_guard, out_guard, model_used, latency)
        return AgentResponse(
            role=self.role,
            agent_name=self.agent_name,
            content=out_guard.sanitized_text,
            configured_model=self.engine.configured_model,
            active_model=model_used,
            fallback_used=fallback_used,
            llm_error=err,
            latency_ms=latency,
            input_guard=in_guard,
            output_guard=out_guard,
            audit_entry=audit,
            suggested_prompts=self.suggested_prompts,
        )


def get_two_agent_registry() -> Dict[str, Any]:
    """Instantiate and return the strictly enforced TWO-agent registry."""
    engine = GeminiEngine()
    registry = {
        "citizen": CitizenAgent(engine),
        "govt": GovtOfficialAgent(engine),
    }
    assert tuple(registry.keys()) == ALLOWED_ROLES, "Only two agents (citizen, govt) are permitted."
    return registry
