"""Operator-selected, profile-local routes for new repeat-safe objectives."""
from __future__ import annotations

import re


def route(spec, assignee, creator, parent, goal, contract):
    from hermes_cli import config, handoff

    if (parent or handoff._restricted() or not assignee or assignee != creator
            or assignee != handoff.current_profile_name() or goal is False
            or config.load_config().get("kanban", {}).get("objective_lanes") is not True):
        raise ValueError("objective: lanes require an enabled, unpinned owner and goal mode")
    if spec["lane"] in ("draft", "verification") and contract == "local-only" and "return_on" not in spec:
        return dict(spec, return_on={"kind": "interrupted_read_only"})
    if spec["lane"] == "decision" and contract == "local-only" and "return_on" not in spec:
        return spec
    if (spec["lane"] == "build" and contract != "local-only" and not contract.startswith("https://")
            and "return_on" not in spec and spec.get("endpoint") == "positive"):
        return spec
    raise ValueError("objective: unsupported lane or contract")


_DIGEST = re.compile("[0-9a-f]{64}")


def _key(item):
    from cryptography.hazmat.primitives.asymmetric import ec
    return ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), bytes.fromhex(item["public_key"]))


def validate_decision(criteria):
    if set(criteria) != {"result"}:
        raise ValueError("objective: expected one independently evaluated result")
    item = criteria["result"]
    if (not isinstance(item, dict) or set(item) != {"check", "input_sha256", "evaluator_sha256", "public_key"}
            or not all(isinstance(value, str) for value in item.values())
            or not all(_DIGEST.fullmatch(item[k]) for k in ("input_sha256", "evaluator_sha256"))
            or not re.fullmatch("0[23][a-f0-9]{64}", item["public_key"])):
        raise ValueError("objective: pin input, evaluator and compressed P-256 public key")
    _key(item)


def _verify(state, cid, body):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec

    attempt = state["attempt_sha256"]
    prefix = f"decision-v1:{attempt}:"
    if not attempt or not body.startswith(prefix) or len(body) > 320:
        return None
    criterion = state["contract"]["criteria"]["result"]
    match = re.fullmatch(r"(positive|negative|technical_hold):([0-9a-f]{64}):([0-9a-f]{16,144})", body[len(prefix):])
    if not match:
        return None
    endpoint, digest, signature = match.groups()
    try:
        _key(criterion).verify(bytes.fromhex(signature), body.rsplit(":", 1)[0].encode(), ec.ECDSA(hashes.SHA256()))
    except (InvalidSignature, ValueError):
        return None
    return dict(endpoint=endpoint, output_sha256=digest, attempt_sha256=attempt,
                input_sha256=criterion["input_sha256"], evaluator_sha256=criterion["evaluator_sha256"],
                run_id=state["run_id"], comment=cid)


def ingest(conn, task_id, cid, body):
    """Index at most two authenticated envelopes per claim in the comment's transaction."""
    from hermes_cli import kanban_db as kb, objectives

    state = objectives.status(conn, task_id)
    if not state or state["contract"].get("lane") != "decision":
        return
    existing = state["evaluation"]
    if existing and existing["endpoint"] == "technical_hold":
        return
    receipt = _verify(state, cid, body)
    if receipt and (not existing or receipt != dict(existing, comment=cid)):
        kb._append_event(conn, task_id, "objective_decision", receipt, run_id=state["run_id"])


def decision(conn, state):
    """Reauthenticate the original envelope. Never trust comment authors or model claims.

    The attempt commits to the board, claim, and entire contract including input,
    evaluator and operator-pinned public key. Missing indexed proof or conflicting
    authenticated decisions hold the attempt, never the other way around.
    """
    import json

    rows = conn.execute("SELECT e.payload,c.body,c.id FROM task_events e LEFT JOIN task_comments c "
                        "ON c.task_id=e.task_id AND c.id=json_extract(e.payload,'$.comment') "
                        "WHERE e.task_id=? AND e.run_id=? AND e.kind='objective_decision' LIMIT 2",
                        (state["task_id"], state["run_id"])).fetchall()
    if not rows:
        return None
    payload, body, cid = rows[0]
    if len(rows) == 1 and body and (proof := _verify(state, cid, body)) and proof == json.loads(payload):
        return proof
    return {"endpoint": "technical_hold"}
