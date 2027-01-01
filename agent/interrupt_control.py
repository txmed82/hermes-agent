"""Interrupt / steer / redirect control surface for ``AIAgent``.

Soft/hard interrupt requests, tool-thread interrupt propagation, pending steer/redirect queues.
Extracted from ``run_agent.py``; every method resolves through ``AIAgent``'s MRO unchanged.
"""
import contextlib
import logging
import threading
from typing import Any, Literal, NamedTuple, Optional

from agent.interrupt_compat import request_hard_interrupt
from tools.context import request_yield as _request_yield
from tools.context import set_interrupt as _set_interrupt

# Same logger name as the origin module so log records / caplog filters are unchanged.
logger = logging.getLogger("run_agent")

# ``interrupt()`` categories that mean a human stopped the turn. Any other ``_tool_interrupt_reason`` was
# supplied by a system producer via ``tool_reason`` (watchdogs, lease loss, lifecycle cancellation) and is
# attributed to it in the turn exit reason instead of being booked as a user stop (#112647).
_REASON_HARD_STOP = "explicit stop requested"
_REASON_NEW_MESSAGE = "user sent a new message"
_REASON_USER_INTERRUPT = "user interrupt"
USER_INTERRUPT_REASONS = frozenset({_REASON_HARD_STOP, _REASON_NEW_MESSAGE, _REASON_USER_INTERRUPT})
# ``tool_reason`` the gateway's restart/shutdown stop passes (gateway.run._INTERRUPT_TOOL_REASON_GATEWAY_SHUTDOWN).
_REASON_GATEWAY_SHUTDOWN = "gateway shutdown"


def _interrupt_reason(agent) -> Optional[str]:
    return getattr(agent, "_tool_interrupt_reason", None)


def interrupt_issuer(agent) -> Optional[str]:
    """Slug of the system producer behind the pending interrupt, or ``None`` for a human stop."""
    reason = _interrupt_reason(agent)
    if not reason or reason in USER_INTERRUPT_REASONS:
        return None
    return str(reason).strip().replace(" ", "_")


def is_user_stop(agent) -> bool:
    """True when the pending interrupt is the user's own Stop: a hard cancel with no system issuer.
    An incoming message (soft) and system producers (watchdogs, timeouts, shutdown, a lost lease)
    are not a Stop, so they never drop an acknowledged steer."""
    hard = getattr(agent, "_hard_interrupt_requested", None)
    is_set = getattr(hard, "is_set", None)
    return (
        callable(is_set) and bool(is_set())
        and _interrupt_reason(agent) == _REASON_HARD_STOP
    )


class TurnEndSettlement(NamedTuple):
    """What a turn's end settled in one step: the steer to hand back (``None`` after a Stop) and whether the
    pending interrupt was the user's Stop. The flags are cleared by then, so this is the turn's Stop decision,
    a Stop that landed after the loop (during finalizer cleanup) included."""

    leftover: Optional[str]
    user_stop: bool


def settle_turn_end_steer(agent) -> TurnEndSettlement:
    """Clear the interrupt at a turn's end; the leftover steer to hand back is dropped when the pending
    interrupt is the user's Stop. Agents with the mixin do it as one step; ``__init__``-less stand-ins keep
    the separate check, drain and clear."""
    settle = getattr(agent, "_settle_turn_end_steer", None)
    if callable(settle):
        return settle()
    user_stop = is_user_stop(agent)
    leftover = None if user_stop else (getattr(agent, "_drain_leftover_steer", None) or agent._drain_pending_steer)()
    if user_stop:
        agent.clear_interrupt(hard_cancel=True)
    else:
        agent.clear_interrupt()
    return TurnEndSettlement(leftover, user_stop)


def interrupt_skip_wording(agent) -> str:
    """Reason a tool call was skipped/cancelled, in words safe for tool output.

    Derived from the RECORDED reason rather than the call site, so a system-initiated
    abort reads as one instead of asserting a user message that never existed (#130207)."""
    reason = _interrupt_reason(agent)
    if not reason:
        return "Turn interrupted"
    if reason in USER_INTERRUPT_REASONS:
        return reason.capitalize()
    return f"Turn aborted — {str(reason).replace('_', ' ')}"


def cancellation_cause(agent, *, started: bool, issuer: Optional[str] = None) -> dict[str, str]:
    """``{issuer, phase}`` for a call cut short. ``issuer`` is the given cause (``timeout`` for a deadline), else the
    pending interrupt's system producer slug, else ``user``; ``phase`` is ``not_started`` (the call never reached
    its executor) or ``in_flight`` (it may have acted)."""
    return {"issuer": issuer or interrupt_issuer(agent) or "user", "phase": "in_flight" if started else "not_started"}


def cancellation_metadata(agent, *, started: bool) -> dict[str, Any]:
    """Who cut a tool call short and when, for its terminal ``post_tool_call``: ``{error_type, error_message,
    cancellation}`` (``cancellation_cause``). Only the plain user interrupt (Ctrl+C, a bare ``interrupt()``) keeps
    the legacy ``keyboard_interrupt`` code; another human stop is ``user_interrupt`` and a system producer is never
    booked as a user action (``tool_interrupted``)."""
    issuer = interrupt_issuer(agent)
    if issuer is not None:
        error_type = "tool_interrupted"
    elif _interrupt_reason(agent) == _REASON_USER_INTERRUPT:
        error_type = "keyboard_interrupt"
    else:
        error_type = "user_interrupt"
    what = "interrupted while running; its effects are unknown" if started else "cancelled"
    return {
        "error_type": error_type,
        "error_message": f"Tool execution {what}. {interrupt_skip_wording(agent)}",
        "cancellation": cancellation_cause(agent, started=started),
    }


def interrupted_during_api_call_reason(agent) -> str:
    """Turn exit reason for an API call cut short by an interrupt (``turn_explainers`` matches the prefix)."""
    issuer = interrupt_issuer(agent)
    return f"interrupted_during_api_call({issuer})" if issuer else "interrupted_during_api_call"


def _fence_cancel_before_commit(fence, *, when_in_flight: bool, failure_log: str) -> None:
    """Call ``type(fence).cancel_before_commit(fence)`` when ``commit_in_flight`` matches.

    Hard-cancel admission has two halves (#99758 P1). BEFORE the generation claim is
    consumed only a commit already in flight is waited out (the call blocks on the fence
    lock and returns False WITHOUT setting ``_cancelled``) — cancelling a still-pending
    fence there would be irreversible for an abort that may yet be declined. AFTER the
    claim survived, only a still-pending commit is cancelled; one that started meanwhile
    owns the fence and completes on its own."""
    if fence is None or bool(getattr(fence, "commit_in_flight", False)) is not when_in_flight:
        return
    cancel_before_commit = getattr(type(fence), "cancel_before_commit", None)
    if callable(cancel_before_commit):
        try:
            cancel_before_commit(fence)
        except Exception:
            logger.debug(failure_log, exc_info=True)


def _ic_lock(agent, attr: str):
    """``with`` the lock stored at ``attr`` when present; __init__-less test stubs run unlocked."""
    lock = vars(agent).get(attr)
    return contextlib.nullcontext() if lock is None else lock


def _ic_slot(agent, lock_attr: str, slot: str):
    """Read the pending-text ``slot`` guarded by ``lock_attr``. An initialized agent always has both
    attributes, so under the lock the slot is read directly and a missing one fails loud (a real bug);
    only ``__init__``-less test stubs (no lock) get the ``getattr`` fallback."""
    if getattr(agent, lock_attr, None) is None:
        return getattr(agent, slot, None)
    return getattr(agent, slot)


class SteerPart(NamedTuple):
    """One buffered steer. ``ticket`` names one submission (a gateway transfer); ``voice`` is the mode the
    surface said it was spoken in (agent/voice_turn_route.py ``VOICE_ASIDE_MODES``), None when typed.
    ``submission`` is the id the gateway acknowledged it with; the row it becomes carries it, so a client
    can tell its own bubble from an equal message."""
    ticket: Any
    text: str
    voice: Optional[str] = None
    submission: Optional[str] = None


def _steer_parts(agent) -> list:
    """The buffered steers as ``SteerPart`` s; ``_pending_steer`` is their newline join. A buffer another
    writer set directly is one ticketless, typed part."""
    pending = _ic_slot(agent, "_pending_steer_lock", "_pending_steer")
    parts = vars(agent).get("_pending_steer_parts") or []
    if "\n".join(part.text for part in parts) != (pending or ""):
        return [SteerPart(None, pending)] if pending else []
    return list(parts)


def _set_steer_parts(agent, parts: list) -> None:
    agent._pending_steer_parts = parts
    agent._pending_steer = "\n".join(part.text for part in parts) or None


def last_drained_steer_parts(agent, steer_text: str) -> list:
    """``(text, voice)`` per part of the text the last ``_drain_pending_steer`` returned; one typed part
    when *steer_text* is not that drain's (a stand-in agent, a text another writer built)."""
    drained, parts = vars(agent).get("_steer_last_drain", (None, None))
    if drained != steer_text or not parts:
        return [(steer_text, None)]
    return [(part.text, part.voice) for part in parts]


def begin_turn_steering(agent) -> None:
    """Turn start: reset both marks. ``_turn_user_intervened``: a steer, redirect or any interrupt landed
    mid-turn (the result reports whether the turn ran untouched). ``_turn_user_steered``: the user's own
    words joined this turn (a steer or redirect only); one buffered before the loop began (the gateway's
    latched steers) joins it too, so it already counts."""
    agent._turn_user_intervened = False
    with _ic_lock(agent, "_pending_steer_lock"):
        agent._turn_user_steered = bool(getattr(agent, "_pending_steer", None))


def _redirect_text(parts: list[SteerPart]) -> Optional[str]:
    return "\n\n[Additional user correction]\n".join(part.text for part in parts) or None


def _steer_fates(agent) -> dict:
    """``{ticket: False | "sent" | "unconfirmed" | "answered"}`` for steers outside the steer buffer.
    ``False`` while a redirect is pending or dropped unread; ``"sent"`` once drained into the turn's
    messages; ``"unconfirmed"`` when dispatched natively to Codex (never promoted by a fallback model
    response that did not carry the text); ``"answered"`` once a model response came back after a
    transcript drain (``note_model_response``). ``withdraw_steer`` pops each ticket once."""
    return vars(agent).setdefault("_steer_ticket_fates", {})


_SENT, _UNCONFIRMED, _ANSWERED = "sent", "unconfirmed", "answered"
_EVIDENCE_BY_STATE = {
    _ANSWERED: "consumed",
    _SENT: "needs_confirmation",
    _UNCONFIRMED: "needs_confirmation",
}


def note_model_response(agent) -> None:
    """The response boundary: a model response returned, so every steer sent so far was read."""
    with _ic_lock(agent, "_pending_steer_lock"):
        fates = _steer_fates(agent)
        for ticket, state in fates.items():
            if state == _SENT:
                fates[ticket] = _ANSWERED


def _undispatched_steer_rows(agent) -> list:
    """``[(stage_id, row, parts)]``: transcript rows built from a drain that carried a ticketed steer,
    appended to ``messages`` but not yet carried by a dispatched model request (``note_model_dispatch``
    clears it). ``stage_id`` lives on ``row[_STEER_STAGE_KEY]`` until dispatch or take-back so copies
    made by pre-dispatch pruning still match."""
    return vars(agent).setdefault("_steer_undispatched_rows", [])


_STEER_STAGE_KEY = "_hermes_steer_stage_id"


def _is_row_unpersisted(row: dict) -> bool:
    from agent.context_compressor import _DB_PERSISTED_MARKER
    return not row.get(_DB_PERSISTED_MARKER)


def reconcile_steer_tickets(agent) -> dict:
    """``{ticket: state}`` for each ticketed steer the turn still owns: ``pending`` while buffered,
    dropped unread, or staged in an unpersisted undispatched row; ``consumed`` when a model response
    came back after it was sent; ``needs_confirmation`` when sent with no response yet; ``unknown``
    when delivered with no evidence recorded."""
    states = {}
    with _ic_lock(agent, "_pending_redirect_lock"):
        for part in vars(agent).get("_pending_redirect_parts") or ():
            if part.ticket is not None:
                states[part.ticket] = "pending"
    with _ic_lock(agent, "_pending_steer_lock"):
        for part in _steer_parts(agent):
            if part.ticket is not None:
                states[part.ticket] = "pending"
        for _stage_id, row, parts in _undispatched_steer_rows(agent):
            if _is_row_unpersisted(row):
                for part in parts:
                    if part.ticket is not None:
                        states[part.ticket] = "pending"
        fates = dict(_steer_fates(agent))
    evidence = getattr(agent, "steer_evidence", None)
    for ticket, state in fates.items():
        if ticket in states:
            continue
        if state is False:
            states[ticket] = "pending"
        else:
            mapped = _EVIDENCE_BY_STATE.get(state)
            if mapped is None and callable(evidence):
                mapped = evidence(ticket)
            states[ticket] = mapped or "unknown"
    return states


def hand_back_unapplied_redirect(agent) -> None:
    """The restart cap ended the turn with corrections it never took: buffer each as a steer again, with its
    own voice and submission id, so they become the next user turn (``_drain_leftover_steer``)."""
    text = agent._drain_pending_redirect(unapplied=True)
    parts = vars(agent).pop("_redirect_unapplied_parts", None) or ([SteerPart(None, text)] if text else [])
    for part in parts:
        agent.steer(part.text, **({"voice": part.voice} if part.voice else {}),
                    **({"submission": part.submission} if part.submission else {}))


def _submission_metadata(parts: list[SteerPart]) -> dict:
    """The row metadata naming every acknowledged send in *parts*, ``{}`` without one."""
    ids = [part.submission for part in parts if part.submission]
    return {"submission_id": ids[0], **({"submission_ids": ids} if len(ids) > 1 else {})} if ids else {}


def name_leftover_row(agent, text: Any, row: dict) -> None:
    """Stamp the row of the turn the steers a finished turn left over became (``_drain_leftover_steer``).
    Only the very next turn can be it, and only one that runs those words and names no send of its own."""
    words, metadata = vars(agent).pop("_steer_leftover_named", None) or (None, None)
    own = row.get("display_metadata") or {}
    if metadata and isinstance(text, str) and text.strip() == words and "submission_id" not in own:
        row["display_metadata"] = {**own, **metadata}


def _stage_drained_row(agent, drain_attr: str, expected_text: str, row: dict) -> None:
    with _ic_lock(agent, "_pending_steer_lock"):
        drained, parts = vars(agent).get(drain_attr, (None, None))
        if drained != expected_text or not parts:
            return
        if named := _submission_metadata(parts):
            row["display_metadata"] = {**(row.get("display_metadata") or {}), **named}
        if any(part.ticket is not None for part in parts):
            seq = vars(agent).get("_steer_stage_seq", 0) + 1
            vars(agent)["_steer_stage_seq"] = seq
            row[_STEER_STAGE_KEY] = seq
            _undispatched_steer_rows(agent).append((seq, row, list(parts)))


def stage_steer_row(agent, steer_text: str, row: dict) -> None:
    """Stamp the row a drain of *steer_text* became with its submission ids and, when that drain held a
    ticketed steer, record it: until a
    request carrying it is dispatched, ``take_back_undispatched_steers`` can still return it unread."""
    _stage_drained_row(agent, "_steer_last_drain", steer_text, row)


def stage_redirect_row(agent, redirect_text: str, row: dict) -> None:
    """Record the row a redirect drain of *redirect_text* became, using its own drain slot so a
    subsequent tool-tail steer drain cannot clobber it."""
    _stage_drained_row(agent, "_redirect_last_drain", redirect_text, row)


def detach_undispatched_steer_rows(agent, messages: list) -> list[dict]:
    """Temporarily pull the trailing unpersisted suffix starting at the first staged steer/redirect
    row out of ``messages`` before compaction, pruning, or intermediate checkpoint flushes, so
    rotating compaction neither persists an unsent correction prematurely nor reorders simultaneous
    steer + redirect rows."""
    detached: list[dict] = []
    with _ic_lock(agent, "_pending_steer_lock"):
        staged = _undispatched_steer_rows(agent)
        if not staged:
            return detached
        stage_ids = {sid for sid, row, _parts in staged if _is_row_unpersisted(row)}
        row_ids = {id(row) for _sid, row, _parts in staged if _is_row_unpersisted(row)}
        first_idx = next(
            (
                i for i, msg in enumerate(messages)
                if isinstance(msg, dict)
                and (id(msg) in row_ids or msg.get(_STEER_STAGE_KEY) in stage_ids)
                and _is_row_unpersisted(msg)
            ),
            None,
        )
        if first_idx is not None:
            detached = messages[first_idx:]
            del messages[first_idx:]
    return detached


def reattach_undispatched_steer_rows(messages: list, detached: list[dict]) -> list:
    """Restore staged undispatched steer rows detached around compaction/pruning."""
    if detached:
        messages.extend(detached)
    return messages


def note_model_dispatch(agent) -> None:
    """The dispatch boundary: a model request carrying every staged steer row is going out, so none of
    them may be handed back (re-running one would duplicate a correction the model may have read)."""
    with _ic_lock(agent, "_pending_steer_lock"):
        staged = _undispatched_steer_rows(agent)
        for _stage_id, row, _parts in staged:
            row.pop(_STEER_STAGE_KEY, None)
        staged.clear()


def take_back_undispatched_steers(agent, messages: list) -> int:
    """The turn ends before dispatching the request that would carry a staged steer row (an interrupt,
    budget exit, preflight break, or rate-limit exit landed after the drain): take the row out of
    ``messages`` and put its steers back in the buffer, tickets unread, so the owner's settlement
    returns each transfer to its queue place and it runs once. A row already persisted stays (its
    text is in the transcript; re-running it would duplicate it). Returns the number of rows taken
    back."""
    taken = 0
    with _ic_lock(agent, "_pending_steer_lock"):
        staged = _undispatched_steer_rows(agent)
        restored: list = []
        for stage_id, row, parts in staged:
            index = next(
                (i for i, m in enumerate(messages)
                 if isinstance(m, dict) and (m is row or m.get(_STEER_STAGE_KEY) == stage_id)),
                None,
            )
            if index is None or not _is_row_unpersisted(messages[index]) or not _is_row_unpersisted(row):
                row.pop(_STEER_STAGE_KEY, None)
                continue
            messages[index].pop(_STEER_STAGE_KEY, None)
            row.pop(_STEER_STAGE_KEY, None)
            del messages[index]
            for part in parts:
                _steer_fates(agent).pop(part.ticket, None)
            restored.extend(parts)
            taken += 1
        staged.clear()
        if restored:  # drained first, so they go back ahead of anything steered since
            _set_steer_parts(agent, restored + _steer_parts(agent))
    return taken


def notify_steer_drained(agent: Any, steer_text: str, stage: Literal["before_request", "after_tools"]) -> None:
    """Tell ``on_steer_drained`` observers which steer text the turn just appended as a user row.
    Observers only: the row is already in place and a failing plugin never affects it."""
    try:
        from hermes_cli import lifecycle
        if not lifecycle.has_hook("on_steer_drained"):
            return
        lifecycle.invoke_hook(
            "on_steer_drained", session_id=agent.session_id or "",
            turn_id=agent._current_turn_id or "", platform=agent.platform or "",
            text=steer_text, stage=stage,
        )
    except Exception:
        logger.debug("on_steer_drained dispatch failed", exc_info=True)


def requeue_drained_steer(agent, steer_text: str) -> None:
    """Put drained steer text back (nothing took it). When it is the last drain's text, its parts go back
    with their tickets, so a transfer in it reads unconsumed again."""
    with _ic_lock(agent, "_pending_steer_lock"):
        drained, parts = vars(agent).pop("_steer_last_drain", (None, None))
        if drained != steer_text or not parts:
            parts = [SteerPart(None, steer_text)]
        for part in parts:
            _steer_fates(agent).pop(part.ticket, None)
        _set_steer_parts(agent, _steer_parts(agent) + parts)


def _ic_codex_method(agent, name: str):
    """Codex app-server owns its model/tool loop; return its ``name`` hook or None."""
    if getattr(agent, "api_mode", None) != "codex_app_server":
        return None
    method = getattr(getattr(agent, "_codex_session", None), name, None)
    return method if callable(method) else None


def _ic_abort_active_request(agent, reason: str, failure_log: str) -> None:
    """Shut the registered in-flight request's sockets (cron turns register their client here)."""
    abort = getattr(agent, "_active_request_abort", None)
    if callable(abort):
        try:
            abort(reason)
        except Exception:
            logger.debug(failure_log, exc_info=True)


def _ic_signal_tool_workers(agent, active: bool, **kw) -> None:
    """Fan the tool interrupt bit out to concurrent-tool worker tids.

    ``is_interrupted()`` inside a tool only sees its own tid, so without this a hung
    concurrent tool runs to its own timeout (and a stale bit could survive a turn
    boundary onto a recycled tid). getattr covers __init__-less stubs."""
    tracker = getattr(agent, "_tool_worker_threads", None)
    tracker_lock = getattr(agent, "_tool_worker_threads_lock", None)
    if tracker is None or tracker_lock is None:
        return
    with tracker_lock:
        worker_tids = list(tracker)
    for tid in worker_tids:
        try:
            _set_interrupt(active, tid, **kw)
        except Exception:
            pass


def _ic_worker_tids(agent) -> list[int]:
    tracker = getattr(agent, "_tool_worker_threads", None)
    tracker_lock = getattr(agent, "_tool_worker_threads_lock", None)
    if tracker is None or tracker_lock is None:
        return []
    with tracker_lock:
        return list(tracker)


def _reset_interrupt_flags(agent, *, preserve_redirect: bool) -> None:
    """Clear the published interrupt state (caller holds ``_pending_redirect_lock``)."""
    agent._interrupt_requested = False
    agent._interrupt_message = agent._tool_interrupt_reason = None
    getattr(agent, "_hard_interrupt_requested", threading.Event()).clear()
    if not preserve_redirect:
        agent._pending_redirect = None
        vars(agent).pop("_pending_redirect_parts", None)
        vars(agent).pop("_preempt_redirect_tickets", None)
        agent._pending_redirect_from_steer = False


def _clear_interrupt_signals(agent) -> None:
    agent._interrupt_thread_signal_pending = False
    if agent._execution_thread_id is not None:
        _set_interrupt(False, agent._execution_thread_id)
    _ic_signal_tool_workers(agent, False)


def _drop_pending_steers(agent) -> None:
    """Drop every buffered steer unread; a ticketed one reads as unconsumed to its ``withdraw_steer``."""
    with _ic_lock(agent, "_pending_steer_lock"):
        for part in _steer_parts(agent):
            if part.ticket is not None:
                _steer_fates(agent)[part.ticket] = False
        _set_steer_parts(agent, [])


class InterruptControlMixin:
    """interrupt()/hard_interrupt()/clear_interrupt()/steer()/redirect() (see module docstring)."""

    _tool_interrupt_reason: Optional[str]  # cleared by _reset_interrupt_flags; declared for the type checker

    def interrupt(
        self, message: Optional[str] = None, *, hard_cancel: bool = False,
        tool_reason: Optional[str] = None, require_generation: Optional[int] = None,
    ) -> bool:
        """Request the agent to interrupt its current tool-calling loop (call from another thread).

        ``hard_cancel``: explicit stop; compression may honor it even while ordinary interrupts are masked.
        ``tool_reason``: trusted fixed category safe for tool output. ``require_generation``: activity-
        generation claim — published only if the turn's generation still matches at the final mutation edge;
        returns False if the turn resumed meanwhile.
        """
        if require_generation is not None:
            # RESERVE the claim under the SAME lock `_touch_activity` stamps with; real progress invalidates
            # it and it is CONSUMED at the final mutation edge, so a resumed turn abandons the abort.
            with self._liveness_activity_lock():
                if getattr(self, "_turn_liveness_activity_generation", 0) != require_generation:
                    return False
                self._turn_liveness_abort_claim = require_generation

        # Tool cancellation attribution stays separate from _interrupt_message, which may carry the user's
        # full next message. An explicit ``tool_reason`` wins on BOTH paths: a system producer that has to
        # stop the turn SOFTLY (batch guards, watchdogs) previously had no way to label itself — passing a
        # message made it look like "the user sent a new message", so the abort was attributed to the user
        # and rendered as a user-stop placeholder (#130207).
        tool_interrupt_reason = (
            (tool_reason or _REASON_HARD_STOP) if hard_cancel
            else (tool_reason or (_REASON_NEW_MESSAGE if message else _REASON_USER_INTERRUPT))
        )

        def _publish_interrupt_state() -> None:
            # A shutdown stop never relabels a user Stop already pending (the user's Stop wins): the turn
            # records the first cause, so it is not announced as interrupted by the restart. A pending
            # redirect (a mid-request correction) is not a Stop: the restart drops it and is the cause.
            if not (tool_reason == _REASON_GATEWAY_SHUTDOWN and getattr(self, "_interrupt_requested", False)
                    and getattr(self, "_tool_interrupt_reason", None) in USER_INTERRUPT_REASONS):
                self._interrupt_message = message
                self._tool_interrupt_reason = tool_interrupt_reason
            self._interrupt_requested = True
            self._turn_user_intervened = True
            # The turn record and the log must agree on WHO asked for the stop (#112647).
            logger.info("Interrupt requested (%s): %s", "hard" if hard_cancel else "soft", tool_interrupt_reason)
            _hard_event = getattr(self, "_hard_interrupt_requested", None) if hard_cancel else None
            if _hard_event is not None:
                _hard_event.set()

        def _fence():  # re-read each time: a finished commit may replace or clear the slot
            return vars(self).get("_active_compression_commit_fence") if hard_cancel else None

        # A hard stop and redirect share one lock so /stop cannot race with an accepted correction and
        # accidentally turn itself into a retry. The blocking in-flight-commit wait runs BEFORE the atomic
        # claim edge (redirect lock still held); the destructive pending-commit cancel runs AFTER the claim
        # survives (#99758 P1).
        with _ic_lock(self, "_pending_redirect_lock"):
            _fence_cancel_before_commit(
                _fence(), when_in_flight=True, failure_log="Compression hard-cancel fence wait failed"
            )
            if require_generation is None:
                # No claim to race: publish WITHOUT the liveness lock (bare AIAgent stand-ins in other
                # suites lack the liveness seam and would AttributeError).
                _publish_interrupt_state()
            else:
                # Final mutation edge: claim consumption and the FIRST observable publication are ONE
                # activity-lock critical section, so either the claim survives and commits before any later
                # activity stamp, or the stamp landed first and the abort declines without publishing.
                with self._liveness_activity_lock():
                    if getattr(self, "_turn_liveness_abort_claim", None) != require_generation:
                        return False
                    self._turn_liveness_abort_claim = None
                    _publish_interrupt_state()
            _fence_cancel_before_commit(
                _fence(), when_in_flight=False, failure_log="Compression hard-cancel fence admission failed"
            )
            _pending_redirect_now = getattr(self, "_pending_redirect", None)
            _user_stop = hard_cancel and tool_interrupt_reason == _REASON_HARD_STOP
            if _pending_redirect_now is not None and not _user_stop:
                # A soft interrupt that wins over a pending correction ends the turn before the redirect
                # is applied; put its parts back ahead of the steer buffer so the finalizer's hand-back
                # delivers the ticketless text and a ticketed transfer stays buffered for its owner (its
                # fate stays undelivered for withdraw_steer). A hard user Stop drops it instead.
                parts = vars(self).pop("_pending_redirect_parts", None) or []
                vars(self).pop("_preempt_redirect_tickets", None)
                if parts:
                    with _ic_lock(self, "_pending_steer_lock"):
                        _set_steer_parts(self, parts + _steer_parts(self))
            else:
                vars(self).pop("_pending_redirect_parts", None)
                vars(self).pop("_preempt_redirect_tickets", None)
            self._pending_redirect = None
            self._pending_redirect_from_steer = False

        # Codex watches a private interrupt event rather than Hermes' per-thread flag.
        _request_interrupt = _ic_codex_method(self, "request_interrupt")
        if _request_interrupt is not None:
            try:
                _request_interrupt()
            except Exception:
                logger.debug("Failed to interrupt Codex app-server turn", exc_info=True)

        # Cron turns request on the conversation thread (no nested interrupt-worker deadlock); their client
        # is registered here so this cross-thread interrupt can still shut the sockets.
        _ic_abort_active_request(self, "interrupt_abort", "Failed to abort active inline request")
        # Scope the tool interrupt to this agent's execution thread so other in-process agents are unaffected.
        if self._execution_thread_id is not None:
            _set_interrupt(True, self._execution_thread_id, reason=tool_interrupt_reason)
            self._interrupt_thread_signal_pending = False
        else:
            # Interrupt arrived before run_conversation bound the execution thread: defer the tool-level
            # signal instead of targeting the caller thread.
            self._interrupt_thread_signal_pending = True
        _ic_signal_tool_workers(self, True, reason=tool_interrupt_reason)
        # Propagate interrupt to any running child agents (subagent delegation)
        with self._active_children_lock:
            children_copy = list(self._active_children)
        for child in children_copy:
            try:
                if hard_cancel:
                    request_hard_interrupt(child, message, tool_reason=tool_interrupt_reason)
                else:
                    child.interrupt(message)
            except Exception as e:
                logger.debug("Failed to propagate interrupt to child agent: %s", e)
        if not self.quiet_mode:
            print("\n⚡ Interrupt requested" + (f": '{message[:40]}...'" if message and len(message) > 40 else f": '{message}'" if message else ""))
        return True

    def hard_interrupt(self, message: Optional[str] = None, *, tool_reason: Optional[str] = None) -> None:
        """Explicit stop preserving the ``interrupt()`` ABI (frontends feature-detect this and fall back to
        legacy ``interrupt()`` for third-party agents). Bypasses dynamic dispatch: legacy subclasses may
        override interrupt(message=None) without hard_cancel."""
        InterruptControlMixin.interrupt(self, message, hard_cancel=True, tool_reason=tool_reason)

    def clear_interrupt(self, *, preserve_redirect: bool = False, hard_cancel: bool = False) -> bool:
        """Clear the interrupt request and per-thread tool signal. ``preserve_redirect`` is only for the
        conversation loop rebuilding the same logical turn after cancelling a model request.
        ``hard_cancel`` also drops an unconsumed pending steer: the aborted turn's next tool iteration
        will no longer happen, and re-injecting the note into the post-stop turn would surprise the
        user. Every other caller (redirect rebuild, error recovery, turn-boundary hygiene) continues
        this session, so the already-accepted steer must survive: it stays buffered for the existing
        drains — the pre-API inject, the post-batch append, or the finalizer's leftover handoff —
        instead of silently vanishing after the surface was told it was delivered."""
        with _ic_lock(self, "_pending_redirect_lock"):
            if preserve_redirect and not _ic_slot(self, "_pending_redirect_lock", "_pending_redirect"):
                return False
            _reset_interrupt_flags(self, preserve_redirect=preserve_redirect)
        _clear_interrupt_signals(self)
        self._preempt_requested = False
        if hard_cancel:
            # Hard stop only (see docstring). The comment that used to run unconditionally here
            # claimed a hard interrupt supersedes the steer — but nothing gated this wipe on
            # hard_cancel, so a soft clear dropped a live user message with no trace.
            _drop_pending_steers(self)
        return True

    def _settle_turn_end_steer(self) -> TurnEndSettlement:
        """Turn end: read the user's Stop, take the leftover steer and clear the interrupt as ONE step under
        the lock ``interrupt()`` publishes with. A Stop published first drops the steer (ticketed ones stay
        withdrawable); one arriving during the step waits and then stays set instead of being cleared with
        the steer already handed back. Any other interrupt hands back the ticketless steers and keeps
        ticketed transfers buffered for their owner's ``withdraw_steer``."""
        with _ic_lock(self, "_pending_redirect_lock"):
            user_stop = is_user_stop(self)
            leftover = None if user_stop else self._drain_leftover_steer()
            _reset_interrupt_flags(self, preserve_redirect=False)
            # Inside the lock: a later Stop re-signals the tool threads only after this clear.
            _clear_interrupt_signals(self)
            if user_stop:
                _drop_pending_steers(self)
        with _ic_lock(self, "_pending_steer_lock"):
            _undispatched_steer_rows(self).clear()
        return TurnEndSettlement(leftover, user_stop)

    def steer(self, text: str, *, ticket=None, voice: Optional[str] = None,
              submission: Optional[str] = None) -> bool:
        """Queue user text and, while a turn is live, preempt its current step so the model answers
        the new message right away. Multiple calls concatenate with newlines. Returns False for empty
        text. ``ticket`` names the submission, so ``withdraw_steer`` can settle exactly it, whatever
        text others carry. ``voice``: the surface heard it said aloud, in that mode
        (voice_turn_route.VOICE_ASIDE_MODES)."""
        if not text or not text.strip():
            return False
        cleaned = text.strip()
        with _ic_lock(self, "_pending_steer_lock"):
            _set_steer_parts(self, _steer_parts(self) + [SteerPart(ticket, cleaned, voice, submission)])
            self._turn_user_steered = True
        # The turn no longer ran on its own (first-task-done detection reads this off the result).
        self._turn_user_intervened = True
        self._try_preempt_for_steer()
        return True

    def _take_steer_parts_for_redirect(self) -> list:
        """Move buffered steers out of the steer buffer; caller holds ``_pending_redirect_lock``."""
        with _ic_lock(self, "_pending_steer_lock"):
            parts = _steer_parts(self)
            if not parts:
                return []
            _set_steer_parts(self, [])
        return parts

    def _steer_waits_for_human(self) -> bool:
        """True while one of this turn's threads is blocked on a pending human prompt (approval,
        clarify, sudo). Such a prompt keeps its current handling: the steer buffers as before."""
        from approval.human_wait import human_prompt_waiting_thread_ids

        waiting = human_prompt_waiting_thread_ids()
        if not waiting:
            return False
        tids = set(_ic_worker_tids(self))
        execution_tid = getattr(self, "_execution_thread_id", None)
        if execution_tid is not None:
            tids.add(execution_tid)
        return bool(tids & waiting)

    def _try_preempt_for_steer(self) -> bool:
        """Preempt the in-flight step for a mid-turn steer.

        Model stream active: abort the request through the redirect path (``_pending_redirect`` keeps the
        turn alive; ``InterruptedError`` rebuilds with the correction appended as a real user row).
        Foreground tools running: ask them to yield and flag the wait so the executor stops blocking and
        leaves the cancelled results in place. Pending human prompts, codex app-server native steer and
        hard interrupts keep their existing behavior.
        """
        if getattr(self, "api_mode", None) == "codex_app_server":
            return False
        if getattr(self, "_interrupt_requested", False) and not getattr(self, "_pending_redirect", None):
            _hard = getattr(self, "_hard_interrupt_requested", None)
            if (getattr(self, "_tool_interrupt_reason", None) is not None
                    or getattr(self, "_interrupt_message", None) is not None
                    or (_hard is not None and _hard.is_set())):
                return False  # a real user/system Stop wins; transient internal flags do not block preempt
        if self._steer_waits_for_human():
            return False
        if getattr(self, "_executing_tools", False):
            self._preempt_requested = True
            if not getattr(self, "_executing_tools", False):  # batch ended before the flag landed
                self._preempt_requested = False
                return False
            for tid in _ic_worker_tids(self):
                _request_yield(tid)
            return True
        _model_active = getattr(self, "_model_request_active", None)
        if _model_active is not None and _model_active.is_set() and self._preempt_model_request():
            return True
        return False

    def _preempt_model_request(self) -> bool:
        lock = getattr(self, "_pending_redirect_lock", None)
        if lock is None:
            return False
        with lock:
            # Re-check under the lock: the API call clears the marker under this same lock, so a
            # request that finished between steer()'s check and here is observed as finished (no
            # interrupt with no live request to abort).
            _model_active = getattr(self, "_model_request_active", None)
            if _model_active is None or not _model_active.is_set():
                return False
            existing = _ic_slot(self, "_pending_redirect_lock", "_pending_redirect")
            if getattr(self, "_interrupt_requested", False) and not existing:
                return False
            moved_parts = self._take_steer_parts_for_redirect()
            if not moved_parts:
                return False
            earlier = vars(self).get("_pending_redirect_parts") or ([SteerPart(None, existing)] if existing else [])
            self._pending_redirect_parts = [*earlier, *moved_parts]
            self._pending_redirect = _redirect_text(self._pending_redirect_parts)
            # Any batch carrying a preempted steer gets the priority note, even when a plain
            # redirect was already pending ahead of it.
            self._pending_redirect_from_steer = True
            preempt_tickets = vars(self).setdefault("_preempt_redirect_tickets", set())
            for part in moved_parts:
                if part.ticket is not None:
                    with _ic_lock(self, "_pending_steer_lock"):
                        _steer_fates(self)[part.ticket] = False
                    preempt_tickets.add(part.ticket)
            self._interrupt_requested = True
            self._interrupt_message = None
            self._tool_interrupt_reason = None
            self._turn_user_intervened = True
            self._turn_user_steered = True
        _execution_thread_id = getattr(self, "_execution_thread_id", None)
        if _execution_thread_id is not None:
            _set_interrupt(True, _execution_thread_id)
            self._interrupt_thread_signal_pending = False
        else:
            self._interrupt_thread_signal_pending = True
        _ic_abort_active_request(self, "redirect_abort", "Failed to abort request for steer preempt")
        return True

    def redirect(self, text: str, *, ticket=None, voice: Optional[str] = None,
                 submission: Optional[str] = None) -> bool:
        """Redirect the active turn without converting it into a new task: during a model request only that
        request is cancelled (completed messages kept, partial reasoning becomes assistant context, the
        correction is appended as a real user message, the loop retries); during tool execution it degrades
        to ``steer()``; Codex app-server uses native ``turn/steer``. False when no live turn / empty text."""
        if not text or not text.strip():
            return False
        cleaned = text.strip()

        _native_steer = _ic_codex_method(self, "request_steer")
        if _native_steer is not None:
            with _ic_lock(self, "_pending_redirect_lock"):
                if self._interrupt_requested:
                    return False
                if ticket is not None:
                    with _ic_lock(self, "_pending_steer_lock"):
                        _steer_fates(self)[ticket] = _UNCONFIRMED
            try:
                accepted = bool(_native_steer(cleaned))
                if accepted:
                    self._turn_user_intervened = self._turn_user_steered = True
                    return True
            except Exception as exc:
                from agent.transports.codex_app_server import CodexAppServerTransportError
                if isinstance(exc, TimeoutError) or (
                    isinstance(exc, CodexAppServerTransportError) and exc.post_dispatch
                ):
                    # Request was dispatched to Codex and its acknowledgement timed out or the
                    # transport closed after write: delivery is ambiguous, so keep conservative
                    # evidence and never fall back to replay.
                    self._turn_user_intervened = self._turn_user_steered = True
                    logger.debug("Codex app-server turn/steer outcome ambiguous; keeping ticket unconfirmed", exc_info=True)
                    return True
                logger.debug("Codex app-server turn/steer failed", exc_info=True)
            if ticket is not None:
                with _ic_lock(self, "_pending_steer_lock"):
                    _steer_fates(self).pop(ticket, None)
            return False

        # Never kill a tool to deliver guidance; the steer drain puts it on the final tool result.
        # A foreground terminal command would park that delivery until it exits (a 5-minute
        # `sleep` poller, a build), so steer() preempts the foreground wait and asks tool workers
        # to YIELD: terminal hands its live process to the background and returns; non-yielding
        # calls are abandoned after the grace. A declined steer (pending human prompt or Stop)
        # stays buffered and raises no yield here.
        if getattr(self, "_executing_tools", False):
            accepted = self.steer(cleaned, voice=voice, submission=submission, **({"ticket": ticket} if ticket is not None else {}))
            return accepted

        _model_active = getattr(self, "_model_request_active", None)
        with _ic_lock(self, "_pending_redirect_lock"):
            if _model_active is None or not _model_active.is_set():
                return False  # response completed before we got the lock: surface queues a new turn
            existing = _ic_slot(self, "_pending_redirect_lock", "_pending_redirect")
            if self._interrupt_requested and not existing:
                return False
            # Until the next iteration takes this correction, Stop may still erase the draft.
            # Leave its admission withdrawable even if the redirect is cleared without a drain.
            earlier = vars(self).get("_pending_redirect_parts") or ([SteerPart(None, existing)] if existing else [])
            self._pending_redirect_parts = [*earlier, SteerPart(ticket, cleaned, voice, submission)]
            self._pending_redirect = _redirect_text(self._pending_redirect_parts)
            if not existing:
                self._pending_redirect_from_steer = False
            if ticket is not None:
                with _ic_lock(self, "_pending_steer_lock"):
                    _steer_fates(self)[ticket] = False
            self._interrupt_requested = True
            self._interrupt_message = None
            self._turn_user_intervened = self._turn_user_steered = True

        # Interrupt only the model request — no fan-out to tool workers / child agents as interrupt() does.
        _execution_thread_id = getattr(self, "_execution_thread_id", None)
        if _execution_thread_id is not None:
            _set_interrupt(True, _execution_thread_id)
            self._interrupt_thread_signal_pending = False
        else:
            self._interrupt_thread_signal_pending = True
        _ic_abort_active_request(self, "redirect_abort", "Failed to abort request for redirect")
        return True

    def _has_pending_redirect(self) -> bool:
        """Return whether an active-turn redirect is waiting to be applied."""
        with _ic_lock(self, "_pending_redirect_lock"):
            return bool(_ic_slot(self, "_pending_redirect_lock", "_pending_redirect"))

    def _drain_pending_redirect(self, *, unapplied: bool = False) -> Optional[str]:
        """Take a correction for this iteration. At the restart cap only ticketless parts
        become follow-ups: unread transfers return to their original FIFO positions."""
        return self._drain_pending_redirect_internal(unapplied=unapplied, defer_preempt_tickets=False)[0]

    def _drain_pending_redirect_bundle(self, *, unapplied: bool = False) -> tuple[Optional[str], bool, list]:
        """Atomically take the pending redirect text, whether it came from a steer preemption, and the
        preempted steer tickets awaiting settlement against the actual append."""
        return self._drain_pending_redirect_internal(unapplied=unapplied, defer_preempt_tickets=True)

    def _settle_transferred_steer_tickets(self, tickets, consumed: bool = True) -> None:
        """Settle preempted steer tickets against the actual append (a ticket withdrawn meanwhile stays absent)."""
        if not tickets:
            return
        with _ic_lock(self, "_pending_steer_lock"):
            fates = _steer_fates(self)
            for ticket in tickets:
                if fates.get(ticket) is False:
                    fates[ticket] = _SENT if consumed else False
            pending = vars(self).get("_preempt_redirect_tickets")
            if isinstance(pending, set):
                pending.difference_update(tickets)
                if not pending:
                    vars(self).pop("_preempt_redirect_tickets", None)

    def _drain_pending_redirect_internal(
        self, *, unapplied: bool, defer_preempt_tickets: bool,
    ) -> tuple[Optional[str], bool, list]:
        with _ic_lock(self, "_pending_redirect_lock"):
            text = _ic_slot(self, "_pending_redirect_lock", "_pending_redirect")
            priority = bool(getattr(self, "_pending_redirect_from_steer", False))
            preempt_tickets = set(vars(self).get("_preempt_redirect_tickets") or ())
            self._pending_redirect = None
            self._pending_redirect_from_steer = False
            parts = vars(self).pop("_pending_redirect_parts", []) if text else []
            deferred: list = []
            if unapplied and parts:
                self._redirect_unapplied_parts = parts = [part for part in parts if part.ticket is None]
                text = _redirect_text(parts)
            elif parts:
                with _ic_lock(self, "_pending_steer_lock"):
                    fates = _steer_fates(self)
                    for part in parts:
                        if part.ticket is not None:
                            if defer_preempt_tickets and part.ticket in preempt_tickets:
                                deferred.append(part.ticket)
                            else:
                                fates[part.ticket] = _SENT
                    self._redirect_last_drain = (text, parts)
            if deferred:
                # Keep only the deferred tickets marked until settlement; every other preempt ticket
                # from this batch stays in its withdrawable undelivered state.
                vars(self)["_preempt_redirect_tickets"] = set(deferred)
            else:
                vars(self).pop("_preempt_redirect_tickets", None)
            self._redirect_last_drain_voices = [part.voice for part in parts]
        return text, priority, deferred

    def _drain_pending_steer(self) -> Optional[str]:
        """Return the pending steer text (if any) and clear the slot; None when nothing is pending."""
        with _ic_lock(self, "_pending_steer_lock"):
            text = _ic_slot(self, "_pending_steer_lock", "_pending_steer")
            parts = _steer_parts(self)
            _set_steer_parts(self, [])
            for part in parts:
                if part.ticket is not None:
                    _steer_fates(self)[part.ticket] = _SENT  # answered at the next model response
            self._steer_last_drain = (text, parts)  # requeue_drained_steer restores its tickets
        return text

    def _drain_leftover_steer(self) -> Optional[str]:
        """The turn finalizer's drain: return and clear the ticketless steers (they become the next user
        turn) and keep each ticketed one buffered. A transfer is never a follow-up a restart may discard:
        settlement withdraws it and its admission goes back to its own queue place."""
        with _ic_lock(self, "_pending_steer_lock"):
            parts = _steer_parts(self)
            _set_steer_parts(self, [part for part in parts if part.ticket is not None])
        leftover = [part for part in parts if part.ticket is None]
        self._steer_leftover_voices = [part.voice for part in leftover]  # voice_turn_route.note_leftover_aside
        text = "\n".join(part.text for part in leftover) or None
        if text:  # an empty drain after it must not unname the hand-back
            self._steer_leftover_named = (text.strip(), _submission_metadata(leftover))
        return text

    def steer_evidence(self, ticket) -> Optional[str]:
        """What a drained ticketed steer reached: ``consumed`` (a model response came back after it was
        sent), ``needs_confirmation`` (sent, no response yet); None while buffered or unknown. Read by the
        settlement before ``withdraw_steer`` drops it."""
        with _ic_lock(self, "_pending_steer_lock"):
            state = _steer_fates(self).get(ticket)
        return _EVIDENCE_BY_STATE.get(state)

    def withdraw_steer(self, ticket) -> bool:
        """Settle one ``steer(text, ticket=...)`` by identity (the gateway's transfer of a queued prompt):
        True when no drain handed it to the turn, either still buffered (taken out now; every other steer
        stays, whatever its text) or dropped unread; False once a drain consumed it, or for an unknown one."""
        if ticket is None:
            return False
        # An abandoned claim may never have run its finalizer. Do not leave a withdrawn
        # correction on the cached agent, or remove an identical correction with another ticket.
        with _ic_lock(self, "_pending_redirect_lock"):
            if ticket in (vars(self).get("_preempt_redirect_tickets") or ()):
                return False  # drained into the turn and in flight to append: not withdrawable
            redirects = vars(self).get("_pending_redirect_parts") or []
            if any(part.ticket == ticket for part in redirects):
                self._pending_redirect_parts = [part for part in redirects if part.ticket != ticket]
                self._pending_redirect = _redirect_text(self._pending_redirect_parts)
                # A real Stop clears the parts under this same lock, so only the abandoned
                # redirect's own interrupt can still be set here.
                if not self._pending_redirect and self._interrupt_requested:
                    _reset_interrupt_flags(self, preserve_redirect=False)
                    _clear_interrupt_signals(self)
        with _ic_lock(self, "_pending_steer_lock"):
            parts = _steer_parts(self)
            kept = [part for part in parts if part.ticket != ticket]
            consumed = _steer_fates(self).pop(ticket, True)
            if len(kept) == len(parts):
                return consumed is False
            _set_steer_parts(self, kept)
        return True
