"""A nested session-context bind inside a bound TUI turn must leave the turn's identity intact.

``_sync_bot_capabilities`` runs from ``prompt_turn._prepare_turn_input`` AFTER the turn bound
``_set_session_context(session_key, ui_session_id=sid)``. It re-binds the session context around
the agent rebuild and clears it afterwards. When clearing wiped every session var to ``""``, the
rest of that turn ran with no ``HERMES_SESSION_KEY`` / ``HERMES_UI_SESSION_ID`` (plan mode saw an
underivable key and fail-closed every tool). The nested clear must restore the outer turn scope.
"""

import threading
from types import SimpleNamespace

from gateway.session_context import get_session_env
from tui_gateway import server


def test_bot_capability_rebuild_inside_bound_turn_preserves_turn_identity(monkeypatch):
    sid = "bot-ui-sid"
    key = "bot-session-key"
    old_agent = SimpleNamespace(
        _session_title_hint="Bot Chat", _session_db=None, _owns_session_db=False,
        session_id="20261225_bot_session")
    session = {
        "session_key": key,
        "agent": old_agent,
        "profile_home": None,
        "source": "desktop",
        "cwd": "/tmp/bot-chat",
        "history": [],
        "history_lock": threading.Lock(),
        "history_version": 0,
        "bot_caps_seen": "caps-before",
    }
    seen = {}

    def make_agent(*_args, **_kwargs):
        # The rebuild itself runs under the chat's identity (not the UI id, no empty UI owner).
        seen["key"] = get_session_env("HERMES_SESSION_KEY")
        seen["ui"] = get_session_env("HERMES_UI_SESSION_ID")
        seen["source"] = get_session_env("HERMES_SESSION_SOURCE")
        return SimpleNamespace(_session_db=None, _owns_session_db=False)

    monkeypatch.setattr(server, "_make_agent", make_agent)
    monkeypatch.setattr(server, "_config_model_target", lambda: ("m", ""))
    monkeypatch.setattr(server, "_emit", lambda *_a, **_k: None)
    monkeypatch.setattr("bots.roster_probe.capability_fingerprint", lambda _home: "caps-after")
    with server._sessions_lock:
        server._sessions[sid] = session
    outer = server._set_session_context(key, cwd=session["cwd"], ui_session_id=sid)
    try:
        assert get_session_env("HERMES_SESSION_KEY") == key
        assert get_session_env("HERMES_UI_SESSION_ID") == sid
        assert get_session_env("HERMES_SESSION_ID") == "20261225_bot_session"

        server._sync_bot_capabilities(sid, session)

        assert session["agent"] is not old_agent, "capability change must rebuild the agent"
        assert seen == {"key": key, "ui": sid, "source": "desktop"}
        # The rest of the turn still sees the identity it bound.
        assert get_session_env("HERMES_SESSION_KEY") == key
        assert get_session_env("HERMES_UI_SESSION_ID") == sid
        assert get_session_env("HERMES_SESSION_SOURCE") == "desktop"
        assert get_session_env("HERMES_SESSION_ID") == "20261225_bot_session"
    finally:
        server._clear_session_context(outer)
        with server._sessions_lock:
            server._sessions.pop(sid, None)

    # Leaving the turn still clears the scope explicitly.
    assert get_session_env("HERMES_SESSION_KEY") == ""
    assert get_session_env("HERMES_UI_SESSION_ID") == ""
