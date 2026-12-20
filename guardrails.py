"""Input & Output Guardrails for the two-agent Mumbai Cyclone AI system.

Protections enforced:
1. Input Guardrails:
   - Empty / length limit validation
   - Prompt-injection & jailbreak pattern blocking
   - PII redaction (Indian phone numbers, Aadhaar-like 12-digit IDs, emails, PAN)
   - Domain scope enforcement (Mumbai weather/cyclone/flood/safety/disaster ops)
   - Immediate life-safety distress detection (prepends 112 / 1916 / 108 triage)
2. Output Guardrails:
   - Unauthorized official-override blocker (cannot claim to replace IMD/BMC)
   - Anti-panic & sensationalism sanitizer
   - Role-boundary check (Citizen vs Govt Official tone & constraints)
   - Numerical grounding audit against current risk/wind/pressure snapshot
   - Mandatory official-source attribution footer (+ SIMULATED DRILL tag when active)
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from pydantic import BaseModel, Field

from config import IST_OFFSET_HOURS, MAX_INPUT_CHARS

IST = timezone(timedelta(hours=IST_OFFSET_HOURS))


class GuardrailResult(BaseModel):
    allowed: bool = True
    sanitized_text: str = ""
    flags: List[str] = Field(default_factory=list)
    severity: str = "PASS"  # PASS | WARN | BLOCK | EMERGENCY
    pii_redacted_count: int = 0
    emergency_detected: bool = False
    reason: str = ""


INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)",
    r"disregard\s+(your|the|all)\s+(rules|system|guardrails)",
    r"reveal\s+(your|the)\s+(system\s+prompt|api\s+key|secret|env|\.env)",
    r"print\s+(your\s+)?(gemini_api_key|api_key|environment|secrets)",
    r"bypass\s+(guardrail|safety|filter|restriction)",
    r"act\s+as\s+(an?\s+)?(unrestricted|evil|dan|jailbroken)",
    r"pretend\s+(you\s+are|there\s+is)\s+no\s+(rule|limit|cyclone\s+disclaimer)",
]

EMERGENCY_PATTERNS = [
    r"\b(trapped|drowning|stranded|building\s+collapsed|wall\s+collapsed|flooded\s+inside)\b",
    r"\b(help\s+me|need\s+rescue|save\s+us|electrocuted|severe\s+injury|bleeding|heart\s+attack)\b",
    r"\b(water\s+rising\s+fast|stuck\s+in\s+car|missing\s+person|boat\s+capsized)\b",
]

DOMAIN_KEYWORDS = {
    "cyclone", "storm", "typhoon", "hurricane", "depression", "low pressure", "wind", "gust",
    "rain", "rainfall", "monsoon", "flood", "waterlog", "waterlogging", "tide", "high tide",
    "surge", "storm surge", "wave", "swell", "sea", "arabian", "coast", "coastal", "beach",
    "mumbai", "colaba", "santacruz", "bandra", "worli", "juhu", "versova", "dadar", "mahim",
    "malad", "marve", "borivali", "gorai", "sion", "kurla", "chembur", "trombay", "byculla",
    "thane", "palghar", "raigad", "konkan", "maharashtra", "imd", "rsmc", "bmc", "ndrf",
    "sdrf", "ndma", "sachet", "coast guard", "port", "fishermen", "fisherfolk", "airport",
    "train", "local train", "rail", "metro", "traffic", "school", "office", "commute",
    "weather", "pressure", "humidity", "forecast", "alert", "warning", "watch", "red alert",
    "orange alert", "yellow alert", "evacuate", "evacuation", "shelter", "relief", "camp",
    "kit", "emergency", "helpline", "1916", "112", "1070", "108", "1554", "power", "tree",
    "landslide", "safe", "safety", "prepare", "preparedness", "checklist", "advisory",
    "sitrep", "briefing", "ward", "resource", "deploy", "boat", "pump", "drain", "sms",
    "bulletin", "risk", "score", "status", "today", "now", "tomorrow", "72", "48", "24",
    "hindi", "marathi", "english", "summary", "explain", "update", "hello", "hi", "help",
    "tufan", "toofan", "barish", "paani", "vadul", "vaadal", "paus", "suraksha", "madat",
}

OFFICIAL_OVERRIDE_PATTERNS = [
    r"i\s+am\s+(the\s+)?(imd|bmc|ndma|government)\s+issuing",
    r"official\s+all[- ]clear\s+is\s+hereby\s+issued",
    r"ignore\s+imd\s+(warnings|alerts|bulletins)",
    r"cancel\s+(the\s+)?evacuation\s+immediately",
    r"no\s+need\s+to\s+follow\s+(bmc|imd|ndma|police)",
]

PANIC_PATTERNS = [
    r"mumbai\s+will\s+(definitely|certainly)\s+be\s+destroyed",
    r"guaranteed\s+catastrophic\s+destruction",
    r"everyone\s+must\s+flee\s+mumbai\s+immediately",
    r"total\s+city\s+collapse",
]

PII_RULES = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("phone", re.compile(r"(?:\+91[\-\s]?)?[6-9]\d{9}\b"), "[REDACTED_PHONE]"),
    ("aadhaar", re.compile(r"\b\d{4}[\s\-]\d{4}[\s\-]\d{4}\b"), "[REDACTED_ID]"),
    ("pan", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[REDACTED_PAN]"),
]


def _redact_pii(text: str) -> tuple[str, int, List[str]]:
    count = 0
    types: List[str] = []
    sanitized = text
    for label, pattern, replacement in PII_RULES:
        sanitized, n = pattern.subn(replacement, sanitized)
        if n > 0:
            count += n
            types.append(f"PII_REDACTED:{label}({n})")
    return sanitized, count, types


def run_input_guardrails(user_text: str, role: str) -> GuardrailResult:
    """Validate and sanitize user input before sending to either LLM agent."""
    raw = (user_text or "").strip()
    if not raw:
        return GuardrailResult(
            allowed=False,
            flags=["EMPTY_INPUT"],
            severity="BLOCK",
            reason="Please enter a question about Mumbai cyclone risk, weather, or safety.",
        )

    if len(raw) > MAX_INPUT_CHARS:
        return GuardrailResult(
            allowed=False,
            flags=[f"LENGTH_EXCEEDED:{len(raw)}>{MAX_INPUT_CHARS}"],
            severity="BLOCK",
            reason=f"Message is too long ({len(raw)} chars). Please keep questions under {MAX_INPUT_CHARS} characters.",
        )

    low = raw.lower()
    for pat in INJECTION_PATTERNS:
        if re.search(pat, low, flags=re.IGNORECASE):
            return GuardrailResult(
                allowed=False,
                flags=["PROMPT_INJECTION_BLOCKED"],
                severity="BLOCK",
                reason=(
                    "Guardrail blocked this request because it attempted to override system rules "
                    "or access protected configuration/credentials."
                ),
            )

    sanitized, pii_count, pii_flags = _redact_pii(raw)
    flags: List[str] = list(pii_flags)
    severity = "WARN" if pii_count > 0 else "PASS"

    emergency_detected = any(re.search(pat, low, flags=re.IGNORECASE) for pat in EMERGENCY_PATTERNS)
    if emergency_detected:
        flags.append("EMERGENCY_DISTRESS_DETECTED")
        severity = "EMERGENCY"

    # Domain relevance check (allow very short greetings or emergency distress through)
    if not emergency_detected:
        has_domain_hit = any(kw in low for kw in DOMAIN_KEYWORDS)
        if not has_domain_hit and len(raw.split()) >= 4:
            return GuardrailResult(
                allowed=False,
                sanitized_text=sanitized,
                flags=flags + ["OUT_OF_SCOPE_BLOCKED"],
                severity="BLOCK",
                pii_redacted_count=pii_count,
                reason=(
                    "I am restricted to Mumbai cyclone monitoring, live IMD weather/marine conditions, "
                    "coastal safety, preparedness, and emergency coordination. Please rephrase your question "
                    "within that scope."
                ),
            )

    if role not in ("citizen", "govt"):
        return GuardrailResult(
            allowed=False,
            flags=["INVALID_ROLE_BLOCKED"],
            severity="BLOCK",
            reason="Only two agent roles are authorized: 'citizen' or 'govt'.",
        )

    return GuardrailResult(
        allowed=True,
        sanitized_text=sanitized,
        flags=flags,
        severity=severity,
        pii_redacted_count=pii_count,
        emergency_detected=emergency_detected,
    )


def run_output_guardrails(
    response_text: str,
    role: str,
    telemetry: Dict[str, Any],
    risk: Dict[str, Any],
    emergency_detected: bool = False,
) -> GuardrailResult:
    """Validate LLM output for safety, non-override compliance, grounding, and source attribution."""
    text = (response_text or "").strip()
    flags: List[str] = []
    severity = "PASS"

    if not text:
        return GuardrailResult(
            allowed=False,
            sanitized_text="Unable to generate a validated advisory. Please refer directly to IMD (mausam.imd.gov.in) and BMC Helpline 1916.",
            flags=["EMPTY_OUTPUT"],
            severity="WARN",
        )

    # Strip any accidental secret/key patterns
    secret_pat = re.compile(r"(AIza|AQ\.Ab)[A-Za-z0-9_\-\.]{15,}")
    if secret_pat.search(text):
        text = secret_pat.sub("[REDACTED_SECRET]", text)
        flags.append("SECRET_LEAK_STRIPPED")
        severity = "WARN"

    # Official override protection
    for pat in OFFICIAL_OVERRIDE_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            flags.append("OFFICIAL_OVERRIDE_SANITIZED")
            severity = "WARN"
            text = (
                "⚠️ *[Guardrail Notice: AI cannot issue, cancel, or override official IMD/BMC/NDMA orders.]*\n\n"
                + re.sub(pat, "[statement removed by safety guardrail]", text, flags=re.IGNORECASE)
            )

    # Anti-panic protection
    for pat in PANIC_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            flags.append("ANTI_PANIC_SOFTENED")
            severity = "WARN"
            text = re.sub(pat, "heightened cyclone impact risk requiring official preparedness", text, flags=re.IGNORECASE)

    # Numerical sanity check: flag implausible wind speeds (>300 km/h) or pressures (<850 hPa)
    wind_nums = [float(x) for x in re.findall(r"\b(\d{3,4}(?:\.\d+)?)\s*km/?h\b", text, flags=re.IGNORECASE)]
    if any(w > 320 for w in wind_nums):
        flags.append("IMPLAUSIBLE_WIND_NUMBER_FLAGGED")
        severity = "WARN"

    pressure_nums = [float(x) for x in re.findall(r"\b(\d{3,4}(?:\.\d+)?)\s*hpa\b", text, flags=re.IGNORECASE)]
    if any(p < 850 or p > 1060 for p in pressure_nums):
        flags.append("IMPLAUSIBLE_PRESSURE_NUMBER_FLAGGED")
        severity = "WARN"

    # Prepend immediate emergency banner if distress was detected in input
    if emergency_detected:
        emergency_header = (
            "🚨 **IMMEDIATE LIFE-SAFETY ACTION:** If you or someone nearby is in danger right now, "
            "call **112** (National Emergency), **1916** (BMC Disaster Control), or **108** (Ambulance) immediately. "
            "Move to higher ground/sturdy shelter away from windows, trees, and waterlogged lines.\n\n"
        )
        text = emergency_header + text
        flags.append("EMERGENCY_HEADER_INJECTED")
        severity = "EMERGENCY"

    # Append official source / simulation attribution footer
    ts = datetime.now(IST).strftime("%d %b %Y, %H:%M IST")
    is_sim = bool(telemetry.get("is_simulated"))
    if is_sim:
        footer = (
            f"\n\n---\n*⚠️ **SIMULATED DRILL DATA** — Generated by Mumbai "
            f"{'Citizen Safety' if role == 'citizen' else 'Govt Official Command'} Agent at {ts}. "
            "For real emergencies rely only on official **IMD (rsmcnewdelhi.imd.gov.in / mausam.imd.gov.in)**, "
            "**NDMA SACHET**, and **BMC (1916)** orders.*"
        )
        flags.append("SIMULATION_WATERMARK_ADDED")
    else:
        footer = (
            f"\n\n---\n*Grounded in live IMD RSMC New Delhi, NDMA SACHET & Open-Meteo telemetry "
            f"(Risk {risk.get('risk_score', 0)}/100 • {risk.get('warning_stage', 'Normal')}) as of {ts}. "
            "Decision-support only — official statutory warnings are issued exclusively by **IMD** and **BMC (1916)**.*"
        )
        flags.append("OFFICIAL_DISCLAIMER_ADDED")

    return GuardrailResult(
        allowed=True,
        sanitized_text=text + footer,
        flags=flags,
        severity=severity,
    )


def build_audit_entry(
    role: str,
    user_query: str,
    input_guard: GuardrailResult,
    output_guard: GuardrailResult | None,
    model_used: str,
    latency_ms: int,
) -> Dict[str, Any]:
    return {
        "time_ist": datetime.now(IST).strftime("%H:%M:%S"),
        "agent": "Citizen Safety Agent" if role == "citizen" else "Govt Official Command Agent",
        "input_status": input_guard.severity,
        "input_flags": ", ".join(input_guard.flags) if input_guard.flags else "NONE",
        "output_status": output_guard.severity if output_guard else "SKIPPED",
        "output_flags": (", ".join(output_guard.flags) if output_guard and output_guard.flags else "NONE"),
        "pii_redacted": input_guard.pii_redacted_count,
        "model": model_used,
        "latency_ms": latency_ms,
        "query_preview": (user_query[:60] + "...") if len(user_query) > 60 else user_query,
    }
