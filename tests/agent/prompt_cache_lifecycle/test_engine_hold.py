"""The cache edge asks the context engine's own automatic-compaction hold before it claims a compaction.

Bot Chat (2026-12-17): LCM-X stopped on a retained row and held automatic compaction with its back-off, yet
every settled turn the cache edge still claimed the stretch, ran an attempt that ``_compress_context``'s
gate (or the engine) turned into a no-op, and the Desktop showed a compaction that did nothing.
"""

from types import SimpleNamespace

from tests.agent.prompt_cache_lifecycle.test_compaction import _SENT, _idle_chat, _interactive, _spend_budget, cache_expiry_compaction_due  # noqa: F401

import agent.prompt_cache_lifecycle as pcl


class _Engine(SimpleNamespace):
    """A context engine with the host gate's type-level hook (LCM-X ``_automatic_compression_blocked``)."""

    def _automatic_compression_blocked(self):
        self.gate_reads = getattr(self, "gate_reads", 0) + 1
        if isinstance(self.hold, Exception):
            raise self.hold
        return self.hold


def _engine_chat(monkeypatch, hold):
    agent = _idle_chat(monkeypatch)
    agent.context_compressor = _Engine(**vars(agent.context_compressor), hold=hold)
    return _spend_budget(agent)


def test_an_engine_hold_stops_the_cache_edge_compaction(monkeypatch):
    agent = _engine_chat(monkeypatch, hold=True)
    assert cache_expiry_compaction_due(agent, now=_SENT + 54 * 60) == (False, "engine_hold")
    assert pcl.get_prompt_cache_warmer(agent).claim_edge(now=_SENT + 54 * 60) != "compact"
    assert agent.context_compressor.gate_reads >= 1


def test_the_edge_compacts_once_the_engine_hold_ends(monkeypatch):
    agent = _engine_chat(monkeypatch, hold=True)
    assert cache_expiry_compaction_due(agent, now=_SENT + 54 * 60) == (False, "engine_hold")
    agent.context_compressor.hold = False
    assert cache_expiry_compaction_due(agent, now=_SENT + 54 * 60) == (True, "due")
    assert pcl.get_prompt_cache_warmer(agent).claim_edge(now=_SENT + 54 * 60) == "compact"


def test_a_failing_engine_hold_read_never_blocks(monkeypatch):
    agent = _engine_chat(monkeypatch, hold=RuntimeError("store busy"))
    assert cache_expiry_compaction_due(agent, now=_SENT + 54 * 60) == (True, "due")


def test_a_truthy_non_bool_hold_is_not_a_hold(monkeypatch):
    """Only an explicit ``True`` blocks: a mock or a stray object must not silence compaction."""
    agent = _engine_chat(monkeypatch, hold=object())
    assert cache_expiry_compaction_due(agent, now=_SENT + 54 * 60) == (True, "due")


def test_an_engine_without_the_hook_compacts_as_before(monkeypatch):
    agent = _spend_budget(_idle_chat(monkeypatch))
    assert not hasattr(type(agent.context_compressor), "_automatic_compression_blocked")
    assert cache_expiry_compaction_due(agent, now=_SENT + 54 * 60) == (True, "due")


def test_the_stock_compressor_gate_is_never_called_from_the_edge(monkeypatch):
    """The built-in ``ContextCompressor`` gate arms and expires the anti-thrash recovery window as a side
    effect, so the edge must not run it on an idle poll; a compressor that inherits it compacts as before."""
    from agent.context_compressor import ContextCompressor

    calls = []

    def stock(self, *, ignore_cooldown=False):
        calls.append(self)
        return True

    monkeypatch.setattr(ContextCompressor, "_automatic_compression_blocked", stock)

    class _Stock(SimpleNamespace):
        _automatic_compression_blocked = ContextCompressor._automatic_compression_blocked

    agent = _idle_chat(monkeypatch)
    agent.context_compressor = _Stock(**vars(agent.context_compressor))
    _spend_budget(agent)
    assert cache_expiry_compaction_due(agent, now=_SENT + 54 * 60) == (True, "due")
    assert calls == []
