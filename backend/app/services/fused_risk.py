"""
Phase 3 Services:
- Fused Risk Engine (Engine A Observed ML Flows + Engine B Threat Intelligence)
- MITRE ATT&CK Technique Mapping per CIC-IDS2017 Attack Category
- Optional Critical Alert Webhook Notifier (Slack / Telegram) with Cooldown
- Display-only Firewall Rule Generator (iptables / ufw)
"""

import logging
import os
import time
from typing import Any, Dict, List, Optional

import httpx

from backend.app.services.ip_flow_analyzer import analyze_ip_network_attacks
from backend.app.services.ip_validator import validate_and_classify_ip
from backend.app.services.threat_intel import analyze_ip_threat

logger = logging.getLogger(__name__)

MITRE_ATTACK_MAPPING: Dict[str, Dict[str, str]] = {
    "BENIGN": {"technique_id": "N/A", "technique_name": "Normal Traffic", "tactic": "None"},
    "DDoS": {"technique_id": "T1498", "technique_name": "Network Denial of Service", "tactic": "Impact"},
    "DoS": {"technique_id": "T1499", "technique_name": "Endpoint Denial of Service", "tactic": "Impact"},
    "PortScan": {"technique_id": "T1046", "technique_name": "Network Service Discovery", "tactic": "Discovery"},
    "Bot": {"technique_id": "T1071", "technique_name": "Application Layer Protocol (C2)", "tactic": "Command and Control"},
    "FTP-Patator": {"technique_id": "T1110", "technique_name": "Brute Force (FTP)", "tactic": "Credential Access"},
    "SSH-Patator": {"technique_id": "T1110", "technique_name": "Brute Force (SSH)", "tactic": "Credential Access"},
    "Web Attack": {"technique_id": "T1190", "technique_name": "Exploit Public-Facing Application", "tactic": "Initial Access"},
    "Infiltration": {"technique_id": "T1078", "technique_name": "Valid Accounts / Lateral Movement", "tactic": "Privilege Escalation"},
    "Heartbleed": {"technique_id": "T1190", "technique_name": "OpenSSL Memory Disclosure (CVE-2014-0160)", "tactic": "Credential Access"},
}

# Cooldown tracker for webhook alerts: (source_ip, attack_type) -> last_sent_epoch
_webhook_cooldowns: Dict[tuple, float] = {}
WEBHOOK_COOLDOWN_SECONDS = int(os.getenv("ALERT_WEBHOOK_COOLDOWN_SECONDS", "300"))


def generate_firewall_commands(ip_address: str) -> Dict[str, str]:
    """Generates display-only iptables / ufw commands (never executes anything)."""
    return {
        "iptables": f"sudo iptables -A INPUT -s {ip_address} -j DROP",
        "ufw": f"sudo ufw deny from {ip_address} to any",
    }


async def send_critical_alert_webhook(alert_data: Dict[str, Any]) -> bool:
    """
    Sends an optional Slack or Telegram notification for CRITICAL alerts,
    enforcing a per-(source_ip, attack_type) cooldown to prevent spam.
    """
    if str(alert_data.get("alert_level", "")).upper() != "CRITICAL":
        return False

    slack_url = os.getenv("SLACK_WEBHOOK_URL", "").strip()
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not slack_url and not (tg_token and tg_chat):
        return False

    key = (str(alert_data.get("source_ip", "")), str(alert_data.get("attack_type", "")))
    now = time.time()
    last_sent = _webhook_cooldowns.get(key, 0.0)
    if (now - last_sent) < WEBHOOK_COOLDOWN_SECONDS:
        return False

    _webhook_cooldowns[key] = now
    msg = (
        f"[NIDS CRITICAL ALERT] {alert_data.get('attack_type')} detected from "
        f"{alert_data.get('source_ip')} -> {alert_data.get('destination_ip')} "
        f"(Prob: {alert_data.get('confidence', 0):.1f}%)"
    )

    sent = False
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            if slack_url:
                resp = await client.post(slack_url, json={"text": msg})
                sent = sent or (resp.status_code < 300)
            if tg_token and tg_chat:
                tg_url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
                resp = await client.post(tg_url, json={"chat_id": tg_chat, "text": msg})
                sent = sent or (resp.status_code < 300)
    except Exception as exc:
        logger.warning(f"Critical alert webhook delivery failed: {exc}")
    return sent


async def compute_fused_ip_verdict(
    ip_address: str,
    weight_engine_a: float = 0.45,
    weight_abuseipdb: float = 0.30,
    weight_virustotal: float = 0.25,
) -> Dict[str, Any]:
    """
    Combines Engine A (SVM observed flow behavior) and Engine B (VirusTotal + AbuseIPDB)
    into a transparent 0-100 fused risk score, severity, reason, and recommended action.
    """
    val = validate_and_classify_ip(ip_address)
    if not val["is_valid"]:
        return {"validation": val, "fused_score": None, "severity": "INVALID", "reason": val.get("error")}

    norm_ip = val["ip"]
    eng_a = analyze_ip_network_attacks(norm_ip)
    eng_b = await analyze_ip_threat(norm_ip)

    components: List[Dict[str, Any]] = []

    # Engine A component: malicious flow share (0 - 100)
    total_a = int(eng_a.get("total_flows", 0) or 0)
    has_a = bool(eng_a.get("has_data")) and total_a > 0
    dominant_attack = eng_a.get("most_frequent_attack", "BENIGN") if has_a else "N/A"
    if has_a:
        mal_share = (int(eng_a.get("malicious_flow_count", 0)) / total_a) * 100.0
        components.append({
            "source": "Engine A (SVM Flows)",
            "raw_score": round(mal_share, 2),
            "configured_weight": max(0.0, float(weight_engine_a)),
            "detail": f"{eng_a.get('malicious_flow_count')}/{total_a} malicious flows (dominant: {dominant_attack})",
        })

    # Engine B AbuseIPDB component
    abuse = eng_b.get("abuseipdb", {})
    if abuse.get("available") and abuse.get("status") == "SUCCESS":
        ab_score = float(abuse.get("abuse_confidence_score", 0.0))
        components.append({
            "source": "Engine B (AbuseIPDB)",
            "raw_score": round(ab_score, 2),
            "configured_weight": max(0.0, float(weight_abuseipdb)),
            "detail": f"{int(ab_score)}% abuse confidence ({abuse.get('total_reports', 0)} reports)",
        })

    # Engine B VirusTotal component
    vt = eng_b.get("virustotal", {})
    if vt.get("available") and vt.get("status") == "SUCCESS" and int(vt.get("total_engines", 0)) > 0:
        vt_pct = (int(vt.get("malicious_count", 0)) / int(vt["total_engines"])) * 100.0
        components.append({
            "source": "Engine B (VirusTotal)",
            "raw_score": round(vt_pct, 2),
            "configured_weight": max(0.0, float(weight_virustotal)),
            "detail": f"{vt.get('malicious_count', 0)}/{vt.get('total_engines', 0)} engines flagged malicious",
        })

    mitre = MITRE_ATTACK_MAPPING.get(dominant_attack, MITRE_ATTACK_MAPPING["BENIGN"])

    if not components:
        return {
            "ip_address": norm_ip,
            "validation": val,
            "fused_score": None,
            "severity": "UNKNOWN",
            "dominant_attack_class": dominant_attack,
            "mitre_attack": mitre,
            "reason": "No Engine A flow records and no Engine B threat intelligence available for this IP.",
            "recommended_action": "Collect flow telemetry or configure Engine B API keys before taking containment action.",
            "score_breakdown": [],
            "firewall_commands": generate_firewall_commands(norm_ip),
        }

    total_w = sum(c["configured_weight"] for c in components)
    if total_w <= 0:
        total_w = float(len(components))
        for c in components:
            c["configured_weight"] = 1.0

    fused_score = 0.0
    for c in components:
        eff_w = c["configured_weight"] / total_w
        contrib = c["raw_score"] * eff_w
        c["effective_weight"] = round(eff_w, 4)
        c["weighted_contribution"] = round(contrib, 2)
        fused_score += contrib

    fused_score = round(min(100.0, max(0.0, fused_score)), 1)
    if fused_score >= 75.0:
        severity = "Critical"
        action = "Immediate perimeter block recommended (copy iptables/ufw rule below) and open formal SOC incident."
    elif fused_score >= 50.0:
        severity = "High"
        action = "Apply rate-limiting / temporary firewall block and inspect recent flows."
    elif fused_score >= 25.0:
        severity = "Medium"
        action = "Monitor closely and correlate with additional session logs."
    else:
        severity = "Low"
        action = "No immediate containment required; continue passive monitoring."

    reason = "; ".join(f"{c['source']}: {c['detail']}" for c in components)

    return {
        "ip_address": norm_ip,
        "validation": val,
        "fused_score": fused_score,
        "severity": severity,
        "dominant_attack_class": dominant_attack,
        "mitre_attack": mitre,
        "reason": reason,
        "recommended_action": action,
        "score_breakdown": components,
        "firewall_commands": generate_firewall_commands(norm_ip),
    }
