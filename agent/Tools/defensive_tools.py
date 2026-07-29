from __future__ import annotations
import ipaddress
import os
import re
import subprocess
import uuid
from datetime import datetime, timezone
from typing import Any
from langchain_core.tools import tool
_env_dry_run = os.getenv("DRY_RUN", "true").lower()
DRY_RUN: bool = _env_dry_run not in ("false", "0", "no")

MAX_BLOCK_DURATION_SECONDS: int = int(
    os.getenv("MAX_BLOCK_DURATION_SECONDS", "3600")
)
MAX_RATE_LIMIT_PPS: int = int(os.getenv("MAX_RATE_LIMIT_PPS", "200"))
_RAW_WHITELIST: list[str] = [

    "127.0.0.0/8",
    "::1",

    "192.168.1.1",
    "192.168.1.10",
    "192.168.1.20",

    "169.254.0.0/16",

    "fe80::/10",
]


_extra = os.getenv("IDS_WHITELIST_IPS", "")
if _extra.strip():
    _RAW_WHITELIST.extend(
        [ip.strip() for ip in _extra.split(",") if ip.strip()]
    )


_WHITELIST_NETWORKS: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
_WHITELIST_HOSTS: set[str] = set()

for _raw in _RAW_WHITELIST:
    try:
        net = ipaddress.ip_network(_raw, strict=False)
        _WHITELIST_NETWORKS.append(net)
    except ValueError:
        try:
            addr = ipaddress.ip_address(_raw)
            _WHITELIST_HOSTS.add(str(addr))
        except ValueError:
            pass

TOOL_CALL_REGISTRY: list[dict[str, Any]] = []

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _generate_call_id() -> str:
    return f"tc-{uuid.uuid4().hex[:12]}"


def _validate_ip(ip: str) -> str:

    try:
        addr = ipaddress.ip_address(ip.strip())
        return str(addr)
    except ValueError:
        raise ValueError(f"Adresse IP invalide : '{ip}'")
def _is_whitelisted(ip: str) -> bool:

    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False

    if str(addr) in _WHITELIST_HOSTS:
        return True

    for net in _WHITELIST_NETWORKS:
        try:
            if addr in net:
                return True
        except TypeError:
            continue

    return False
def _validate_duration(duration_seconds: int) -> int:
    if duration_seconds <= 0:
        raise ValueError(
            f"La durée doit être > 0. Reçu : {duration_seconds}"
        )
    if duration_seconds > MAX_BLOCK_DURATION_SECONDS:
        raise ValueError(
            f"Durée maximale dépassée : {duration_seconds}s > "
            f"{MAX_BLOCK_DURATION_SECONDS}s. "
            "Les actions permanentes sont interdites."
        )
    return duration_seconds


def _safe_run(cmd: list[str]) -> tuple[int, str, str]:
    ALLOWED_BINARIES = {"iptables", "nftables", "nft", "ip6tables"}
    if not cmd or cmd[0] not in ALLOWED_BINARIES:
        raise PermissionError(
            f"Binaire non autorisé : '{cmd[0] if cmd else '?'}'. "
            f"Seuls {ALLOWED_BINARIES} sont permis."
        )
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            shell=False,
        )
        return result.returncode, result.stdout, result.stderr
    except FileNotFoundError:
        return -1, "", f"Binaire introuvable : {cmd[0]}"
    except subprocess.TimeoutExpired:
        return -2, "", "Timeout lors de l'exécution de la commande système"


def _register_call(
    tool_name: str,
    params: dict[str, Any],
    result: dict[str, Any],
    dry_run: bool,
) -> dict[str, Any]:
    entry = {
        "call_id": _generate_call_id(),
        "timestamp": _now_iso(),
        "tool": tool_name,
        "params": params,
        "dry_run": dry_run,
        "result": result,
    }
    TOOL_CALL_REGISTRY.append(entry)
    return entry

@tool
def create_alert(
    alert_type: str,
    source_ip: str | None,
    description: str,
    severity: str,
    flow_id: str | None = None,
) -> dict[str, Any]:
    params = {
        "alert_type": alert_type,
        "source_ip": source_ip,
        "description": description,
        "severity": severity,
        "flow_id": flow_id,
    }


    valid_severities = {"low", "medium", "high", "critical"}
    if severity not in valid_severities:
        result = {
            "status": "error",
            "message": (
                f"Sévérité invalide : '{severity}'. "
                f"Valeurs autorisées : {valid_severities}"
            ),
        }
        _register_call("create_alert", params, result, DRY_RUN)
        return result


    normalized_ip: str | None = None
    if source_ip:
        try:
            normalized_ip = _validate_ip(source_ip)
        except ValueError as exc:
            result = {"status": "error", "message": str(exc)}
            _register_call("create_alert", params, result, DRY_RUN)
            return result

    alert_id = f"ALT-{uuid.uuid4().hex[:10].upper()}"

    result = {
        "status": "created",
        "alert_id": alert_id,
        "alert_type": alert_type,
        "source_ip": normalized_ip,
        "severity": severity,
        "description": description,
        "flow_id": flow_id,
        "timestamp": _now_iso(),
        "dry_run": DRY_RUN,
        "message": (
            f"[DRY_RUN] " if DRY_RUN else ""
        ) + f"Alerte {alert_id} créée avec sévérité '{severity}'.",
    }

    _register_call("create_alert", params, result, DRY_RUN)
    return result


@tool
def block_ip_temp(
    source_ip: str,
    duration_seconds: int,
    reason: str,
    flow_id: str | None = None,
) -> dict[str, Any]:
    params = {
        "source_ip": source_ip,
        "duration_seconds": duration_seconds,
        "reason": reason,
        "flow_id": flow_id,
    }
    try:
        normalized_ip = _validate_ip(source_ip)
    except ValueError as exc:
        result = {"status": "error", "message": str(exc)}
        _register_call("block_ip_temp", params, result, DRY_RUN)
        return result
    if _is_whitelisted(normalized_ip):
        result = {
            "status": "blocked_by_whitelist",
            "ip": normalized_ip,
            "message": (
                f"Blocage refusé : {normalized_ip} est dans la whitelist "
                "(IDS, gateway, victime ou localhost protégé)."
            ),
        }
        _register_call("block_ip_temp", params, result, DRY_RUN)
        return result
    try:
        validated_duration = _validate_duration(duration_seconds)
    except ValueError as exc:
        result = {"status": "error", "message": str(exc)}
        _register_call("block_ip_temp", params, result, DRY_RUN)
        return result

    block_id = f"BLK-{uuid.uuid4().hex[:10].upper()}"
    expires_at = datetime.fromtimestamp(
        datetime.now(timezone.utc).timestamp() + validated_duration,
        tz=timezone.utc,
    ).isoformat()
    if DRY_RUN:
        result = {
            "status": "dry_run_ok",
            "block_id": block_id,
            "ip": normalized_ip,
            "duration_seconds": validated_duration,
            "expires_at": expires_at,
            "reason": reason,
            "flow_id": flow_id,
            "dry_run": True,
            "message": (
                f"[DRY_RUN] Blocage simulé de {normalized_ip} "
                f"pour {validated_duration}s. Aucune règle iptables appliquée."
            ),
        }
        _register_call("block_ip_temp", params, result, DRY_RUN)
        return result
    cmds = [
        ["iptables", "-I", "INPUT", "-s", normalized_ip, "-j", "DROP"],
        ["iptables", "-I", "FORWARD", "-s", normalized_ip, "-j", "DROP"],
    ]
    errors_exec: list[str] = []
    for cmd in cmds:
        rc, stdout, stderr = _safe_run(cmd)
        if rc != 0:
            errors_exec.append(f"{' '.join(cmd)} → rc={rc} stderr={stderr}")

    if errors_exec:
        result = {
            "status": "error",
            "block_id": block_id,
            "ip": normalized_ip,
            "errors": errors_exec,
            "message": "Erreur lors de l'application des règles iptables.",
        }
    else:
        result = {
            "status": "blocked",
            "block_id": block_id,
            "ip": normalized_ip,
            "duration_seconds": validated_duration,
            "expires_at": expires_at,
            "reason": reason,
            "flow_id": flow_id,
            "dry_run": False,
            "message": (
                f"IP {normalized_ip} bloquée pour {validated_duration}s "
                f"(expire à {expires_at})."
            ),
        }

    _register_call("block_ip_temp", params, result, DRY_RUN)
    return result


@tool
def unblock_ip(
    source_ip: str,
    reason: str,
    flow_id: str | None = None,
) -> dict[str, Any]:
    params = {"source_ip": source_ip, "reason": reason, "flow_id": flow_id}


    try:
        normalized_ip = _validate_ip(source_ip)
    except ValueError as exc:
        result = {"status": "error", "message": str(exc)}
        _register_call("unblock_ip", params, result, DRY_RUN)
        return result

    if DRY_RUN:
        result = {
            "status": "dry_run_ok",
            "ip": normalized_ip,
            "reason": reason,
            "flow_id": flow_id,
            "dry_run": True,
            "message": (
                f"[DRY_RUN] Déblocage simulé de {normalized_ip}. "
                "Aucune règle iptables retirée."
            ),
        }
        _register_call("unblock_ip", params, result, DRY_RUN)
        return result


    cmds = [
        ["iptables", "-D", "INPUT", "-s", normalized_ip, "-j", "DROP"],
        ["iptables", "-D", "FORWARD", "-s", normalized_ip, "-j", "DROP"],
    ]

    errors_exec: list[str] = []
    for cmd in cmds:
        rc, stdout, stderr = _safe_run(cmd)

        if rc not in (0, 1):
            errors_exec.append(f"{' '.join(cmd)} → rc={rc} stderr={stderr}")

    result = {
        "status": "unblocked" if not errors_exec else "partial_error",
        "ip": normalized_ip,
        "reason": reason,
        "flow_id": flow_id,
        "dry_run": False,
        "errors": errors_exec,
        "message": (
            f"IP {normalized_ip} débloquée."
            if not errors_exec
            else f"Déblocage partiel de {normalized_ip}. Erreurs : {errors_exec}"
        ),
    }
    _register_call("unblock_ip", params, result, DRY_RUN)
    return result


@tool
def rate_limit_ip(
    source_ip: str,
    packets_per_minute: int,
    duration_seconds: int,
    reason: str,
    flow_id: str | None = None,
) -> dict[str, Any]:
    params = {
        "source_ip": source_ip,
        "packets_per_minute": packets_per_minute,
        "duration_seconds": duration_seconds,
        "reason": reason,
        "flow_id": flow_id,
    }


    try:
        normalized_ip = _validate_ip(source_ip)
    except ValueError as exc:
        result = {"status": "error", "message": str(exc)}
        _register_call("rate_limit_ip", params, result, DRY_RUN)
        return result


    if _is_whitelisted(normalized_ip):
        result = {
            "status": "blocked_by_whitelist",
            "ip": normalized_ip,
            "message": (
                f"Rate-limiting refusé : {normalized_ip} est dans la whitelist."
            ),
        }
        _register_call("rate_limit_ip", params, result, DRY_RUN)
        return result


    try:
        validated_duration = _validate_duration(duration_seconds)
    except ValueError as exc:
        result = {"status": "error", "message": str(exc)}
        _register_call("rate_limit_ip", params, result, DRY_RUN)
        return result


    if packets_per_minute <= 0 or packets_per_minute > MAX_RATE_LIMIT_PPS:
        result = {
            "status": "error",
            "message": (
                f"Limite invalide : {packets_per_minute} ppm. "
                f"Doit être entre 1 et {MAX_RATE_LIMIT_PPS}."
            ),
        }
        _register_call("rate_limit_ip", params, result, DRY_RUN)
        return result

    rl_id = f"RL-{uuid.uuid4().hex[:10].upper()}"
    expires_at = datetime.fromtimestamp(
        datetime.now(timezone.utc).timestamp() + validated_duration,
        tz=timezone.utc,
    ).isoformat()

    if DRY_RUN:
        result = {
            "status": "dry_run_ok",
            "rl_id": rl_id,
            "ip": normalized_ip,
            "packets_per_minute": packets_per_minute,
            "duration_seconds": validated_duration,
            "expires_at": expires_at,
            "reason": reason,
            "flow_id": flow_id,
            "dry_run": True,
            "message": (
                f"[DRY_RUN] Rate-limiting simulé de {normalized_ip} "
                f"à {packets_per_minute} ppm pour {validated_duration}s. "
                "Aucune règle iptables appliquée."
            ),
        }
        _register_call("rate_limit_ip", params, result, DRY_RUN)
        return result


    cmd_rl = [
        "iptables",
        "-I", "INPUT",
        "-s", normalized_ip,
        "-m", "limit",
        "--limit", f"{packets_per_minute}/minute",
        "--limit-burst", str(min(packets_per_minute * 2, MAX_RATE_LIMIT_PPS * 2)),
        "-j", "ACCEPT",
    ]
    cmd_drop = [
        "iptables",
        "-A", "INPUT",
        "-s", normalized_ip,
        "-j", "DROP",
    ]

    errors_exec: list[str] = []
    for cmd in [cmd_rl, cmd_drop]:
        rc, stdout, stderr = _safe_run(cmd)
        if rc != 0:
            errors_exec.append(f"{' '.join(cmd)} → rc={rc} stderr={stderr}")

    result = {
        "status": "rate_limited" if not errors_exec else "error",
        "rl_id": rl_id,
        "ip": normalized_ip,
        "packets_per_minute": packets_per_minute,
        "duration_seconds": validated_duration,
        "expires_at": expires_at,
        "reason": reason,
        "flow_id": flow_id,
        "dry_run": False,
        "errors": errors_exec,
        "message": (
            f"Rate-limiting appliqué sur {normalized_ip} à {packets_per_minute} ppm."
            if not errors_exec
            else f"Erreur lors du rate-limiting de {normalized_ip}: {errors_exec}"
        ),
    }
    _register_call("rate_limit_ip", params, result, DRY_RUN)
    return result


@tool
def get_firewall_status(
    source_ip: str | None = None,
) -> dict[str, Any]:
    params = {"source_ip": source_ip}


    active_blocks = [
        entry for entry in TOOL_CALL_REGISTRY
        if entry["tool"] == "block_ip_temp"
        and entry["result"].get("status") in ("blocked", "dry_run_ok")
    ]
    active_rate_limits = [
        entry for entry in TOOL_CALL_REGISTRY
        if entry["tool"] == "rate_limit_ip"
        and entry["result"].get("status") in ("rate_limited", "dry_run_ok")
    ]

    status: dict[str, Any] = {
        "status": "ok",
        "dry_run_mode": DRY_RUN,
        "tool_registry_count": len(TOOL_CALL_REGISTRY),
        "active_blocks_in_session": len(active_blocks),
        "active_rate_limits_in_session": len(active_rate_limits),
        "recent_blocks": [
            {
                "call_id": e["call_id"],
                "timestamp": e["timestamp"],
                "ip": e["result"].get("ip"),
                "duration_seconds": e["result"].get("duration_seconds"),
                "expires_at": e["result"].get("expires_at"),
            }
            for e in active_blocks[-5:]
        ],
        "recent_rate_limits": [
            {
                "call_id": e["call_id"],
                "timestamp": e["timestamp"],
                "ip": e["result"].get("ip"),
                "packets_per_minute": e["result"].get("packets_per_minute"),
                "expires_at": e["result"].get("expires_at"),
            }
            for e in active_rate_limits[-5:]
        ],
    }


    if source_ip:
        try:
            normalized_ip = _validate_ip(source_ip)
        except ValueError as exc:
            result = {"status": "error", "message": str(exc)}
            _register_call("get_firewall_status", params, result, DRY_RUN)
            return result

        ip_entries = [
            entry for entry in TOOL_CALL_REGISTRY
            if entry["result"].get("ip") == normalized_ip
        ]

        status["queried_ip"] = normalized_ip
        status["ip_found_in_registry"] = len(ip_entries) > 0
        status["ip_history"] = [
            {
                "call_id": e["call_id"],
                "tool": e["tool"],
                "timestamp": e["timestamp"],
                "result_status": e["result"].get("status"),
            }
            for e in ip_entries
        ]
        status["ip_is_whitelisted"] = _is_whitelisted(normalized_ip)

    if not DRY_RUN:

        rc, stdout, stderr = _safe_run(
            ["iptables", "-L", "INPUT", "-n", "--line-numbers"]
        )
        if rc == 0:
            status["iptables_input_rules"] = stdout.strip()
        else:
            status["iptables_error"] = stderr.strip()

    _register_call("get_firewall_status", params, status, DRY_RUN)
    return status
DEFENSIVE_TOOLS = [
    create_alert,
    block_ip_temp,
    unblock_ip,
    rate_limit_ip,
    get_firewall_status,
]