"""The model picker keeps working while an update waits for its restart (``hermes_cli/model_skew.py``).

The crash this protects from (#86207, #99859) is reproduced here on a real git checkout: a process that
booted from one commit lazily imports a module of the next one, which asks a cached old module for a name
it does not have.
"""

import contextlib
import importlib
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from gateway import code_skew
from hermes_cli import model_skew
from hermes_cli.inventory import ConfigContext
from hermes_cli.model_switch import ModelSwitchResult

SKEW = ("abc1234567", "def4567890")


def _payload(provider="anthropic", model="claude-a"):
    return {"providers": [
        {"slug": "anthropic", "name": "Anthropic", "models": ["claude-a", "claude-b"],
         "is_current": provider == "anthropic"},
        {"slug": "spark", "name": "Spark", "models": ["glm"], "aliases": ["custom:spark", "spark"],
         "is_current": provider == "spark"},
    ], "model": model, "provider": provider}


def _context(provider="anthropic", model="claude-a"):
    return lambda: ConfigContext(provider, model, "", {}, [])


def _result(provider, model, success=True):
    return ModelSwitchResult(success=success, target_provider=provider, new_model=model)


@pytest.fixture(autouse=True)
def _no_lists_yet(monkeypatch):
    monkeypatch.setattr(model_skew, "_payloads", {})
    monkeypatch.setattr(code_skew, "detect_code_skew", lambda: None)


@pytest.fixture
def builds(monkeypatch):
    """Count payload builds; each returns a fresh ``_payload()``."""
    calls = []
    monkeypatch.setattr("hermes_cli.inventory.build_model_options_payload",
                        lambda ctx, **flags: calls.append(flags) or _payload())
    return calls


@pytest.fixture
def update_lands(monkeypatch):
    """The checkout moves under a process whose warm-up already ran."""
    assert model_skew.load_switch_modules() == []
    return lambda: monkeypatch.setattr(code_skew, "detect_code_skew", lambda: SKEW)


# ── the list ──


def test_current_code_answers_the_build_itself(builds):
    payload = model_skew.model_options(_context(), explicit_only=True, refresh=True)
    assert payload == _payload()  # no extra key: the unskewed answer is what it always was
    assert builds == [{"explicit_only": True, "picker_usage": False, "include_unconfigured": False, "refresh": True}]


@pytest.mark.parametrize("refresh", [False, True])
def test_stale_code_answers_the_last_list_without_building(builds, update_lands, refresh):
    model_skew.model_options(_context(), explicit_only=True)
    update_lands()
    payload = model_skew.model_options(_context(), explicit_only=True, refresh=refresh)
    assert payload == {**_payload(), "restart_pending": True}
    assert len(builds) == 1


def test_stale_code_with_no_list_says_why(builds, update_lands):
    update_lands()
    with pytest.raises(model_skew.RestartPending) as refused:
        model_skew.model_options(_context())
    assert all(rev in str(refused.value) for rev in SKEW)
    assert builds == []


def test_a_variant_nobody_asked_for_before_the_update_still_gets_a_list(builds, update_lands):
    model_skew.model_options(_context(), explicit_only=True)
    update_lands()
    assert model_skew.model_options(_context(), include_unconfigured=True)["providers"]


def test_an_update_landing_mid_build_answers_the_last_list(builds, monkeypatch):
    model_skew.model_options(_context())

    def crash(*_a, **_k):
        monkeypatch.setattr(code_skew, "detect_code_skew", lambda: SKEW)
        raise ImportError("cannot import name 'is_grok_46_family'")
    monkeypatch.setattr("hermes_cli.inventory.build_model_options_payload", crash)
    assert model_skew.model_options(_context())["restart_pending"] is True


def test_a_build_failure_on_current_code_is_still_raised(builds, monkeypatch):
    model_skew.model_options(_context())
    monkeypatch.setattr("hermes_cli.inventory.build_model_options_payload",
                        lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError, match="disk"):
        model_skew.model_options(_context())


def test_a_list_without_models_never_replaces_a_good_one(builds, monkeypatch, update_lands):
    model_skew.model_options(_context())
    monkeypatch.setattr("hermes_cli.inventory.build_model_options_payload",
                        lambda *_a, **_k: {"providers": [], "model": "", "provider": ""})
    assert model_skew.model_options(_context())["providers"] == []
    update_lands()
    assert model_skew.model_options(_context())["providers"]


def test_the_checkmark_follows_a_switch_made_after_the_list_was_built(builds, update_lands):
    model_skew.model_options(_context())
    update_lands()
    payload = model_skew.model_options(_context("custom:spark", "glm"))
    assert (payload["provider"], payload["model"]) == ("custom:spark", "glm")
    assert [row["slug"] for row in payload["providers"] if row["is_current"]] == ["spark"]
    # The kept list itself is untouched.
    assert model_skew.model_options(_context())["provider"] == "anthropic"


def test_lists_are_kept_per_profile(builds, update_lands, tmp_path):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    model_skew.model_options(_context())
    update_lands()
    token = set_hermes_home_override(str(tmp_path / "other"))
    try:
        with pytest.raises(model_skew.RestartPending):
            model_skew.model_options(_context())
    finally:
        reset_hermes_home_override(token)


# ── the pick ──


def test_current_code_resolves_any_pick():
    result = _result("anthropic", "claude-brand-new")
    assert model_skew.resolve_pick(lambda: result, "claude-brand-new") is result
    model_skew.require_listed("anthropic", "claude-brand-new")


@pytest.mark.parametrize(("provider", "requested", "resolved"), [
    ("anthropic", "claude-b", "claude-b"),
    ("anthropic", "Claude-B", "claude-b-20261201"),  # the listed id resolves to its dated spelling
    ("custom:spark", "glm", "glm"),                  # the row's alias, as the resolver spells it
    ("anthropic", "opus", "claude-a"),               # a typed shortcut for a listed model
])
def test_stale_code_switches_to_a_listed_model(builds, update_lands, provider, requested, resolved):
    model_skew.model_options(_context())
    update_lands()
    assert model_skew.resolve_pick(lambda: _result(provider, resolved), requested).new_model == resolved


@pytest.mark.parametrize(("provider", "model"), [("anthropic", "claude-next"), ("spark", "claude-a")])
def test_stale_code_refuses_a_model_it_never_listed(builds, update_lands, provider, model):
    """#99859: the id may exist only in the updated catalog."""
    model_skew.model_options(_context())
    update_lands()
    with pytest.raises(model_skew.RestartPending, match="not in the current model list"):
        model_skew.resolve_pick(lambda: _result(provider, model), model)


def test_stale_code_with_no_list_refuses_before_resolving(update_lands):
    update_lands()
    with pytest.raises(model_skew.RestartPending):
        model_skew.resolve_pick(lambda: pytest.fail("resolved on stale code"))


def test_an_unsuccessful_resolution_keeps_its_own_error(builds, update_lands):
    model_skew.model_options(_context())
    update_lands()
    assert model_skew.resolve_pick(lambda: _result("", "", success=False), "nope").success is False


# ── the crash itself, on a real checkout ──


@pytest.fixture
def updated_checkout(tmp_path, monkeypatch):
    """A process that booted from commit 1 and imported ``skew_dep``; commit 2 is now on disk."""
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                        *args], cwd=tmp_path, check=True, capture_output=True)

    def write(name, text):
        (tmp_path / name).write_text(text, encoding="utf-8")

    git("init", "-q", "-b", "main")
    write("skew_dep.py", "OLD = 1\n")
    write("skew_consumer.py", "from skew_dep import OLD\n")
    write("skew_same.py", "from skew_dep import OLD\nVALUE = OLD\n")
    git("add", "."), git("commit", "-qm", "one")
    monkeypatch.undo()  # drop the autouse "no skew" stub: this fixture uses the real detector
    monkeypatch.setattr(model_skew, "_payloads", {})
    monkeypatch.setattr(code_skew, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(code_skew, "_boot_fingerprint", None)
    monkeypatch.syspath_prepend(str(tmp_path))
    code_skew.record_boot_fingerprint()
    importlib.import_module("skew_dep")
    assert code_skew.detect_code_skew() is None
    write("skew_dep.py", "OLD = 1\nNEW = 2\n")
    write("skew_consumer.py", "from skew_dep import NEW\n")
    write("skew_added.py", "")
    git("add", "."), git("commit", "-qm", "two")
    yield
    for name in ("skew_dep", "skew_consumer", "skew_same", "skew_added"):
        sys.modules.pop(name, None)


def test_the_original_crash_is_real_and_the_guard_stops_it(updated_checkout):
    assert code_skew.detect_code_skew() is not None
    with code_skew.booted_code_only() as refused:
        with pytest.raises(code_skew.StaleImportRefused, match="restart is pending"):
            importlib.import_module("skew_consumer")
        with pytest.raises(code_skew.StaleImportRefused):
            importlib.import_module("skew_added")
    assert refused == ["skew_consumer", "skew_added"]
    # Without the guard the same import is the crash of #86207.
    with pytest.raises(ImportError, match="cannot import name 'NEW'"):
        importlib.import_module("skew_consumer")


def test_a_checkout_imported_through_a_symlink_is_still_guarded(updated_checkout, tmp_path, monkeypatch):
    """The project root is a real path; sys.path can name the same folder another way."""
    link = tmp_path.parent / f"{tmp_path.name}-link"
    link.symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setattr(sys, "path", [str(link), *(p for p in sys.path if p != str(tmp_path))])
    with code_skew.booted_code_only(), pytest.raises(code_skew.StaleImportRefused):
        importlib.import_module("skew_consumer")


def test_a_module_the_update_left_alone_still_loads(updated_checkout):
    with code_skew.booted_code_only() as refused:
        assert importlib.import_module("skew_same").VALUE == 1
        importlib.import_module("skew_dep")  # loaded at boot: the old one, whatever is on disk
    assert refused == []


def test_the_guard_ends_with_its_block_and_covers_only_its_caller(updated_checkout):
    outcome = []

    def other_request():
        try:
            importlib.import_module("skew_added")
            outcome.append("loaded")
        except ImportError as exc:
            outcome.append(exc)
    with code_skew.booted_code_only():
        thread = threading.Thread(target=other_request)
        thread.start()
        thread.join()
    assert outcome == ["loaded"]


def test_a_pick_that_needs_a_changed_module_is_refused_even_when_the_import_error_is_swallowed(updated_checkout):
    model_skew._remember((False, False), _payload())

    def resolve():
        with contextlib.suppress(ImportError):
            importlib.import_module("skew_consumer")
        return _result("anthropic", "claude-b")
    with pytest.raises(model_skew.RestartPending, match="skew_consumer"):
        model_skew.resolve_pick(resolve, "claude-b")

    def commit():
        with model_skew.stale_code_guard():
            importlib.import_module("skew_consumer")
    with pytest.raises(code_skew.StaleImportRefused):
        commit()


def test_a_pick_is_refused_up_front_when_a_module_its_commit_needs_was_never_loaded(updated_checkout, monkeypatch):
    model_skew._remember((False, False), _payload())
    monkeypatch.setattr(model_skew, "_SWITCH_MODULES", ("skew_same", "skew_consumer"))
    with pytest.raises(model_skew.RestartPending, match="skew_consumer"):
        model_skew.resolve_pick(lambda: pytest.fail("resolved"), "claude-b")


def test_hermes_own_swap_needs_no_list_but_never_runs_new_code(updated_checkout, monkeypatch):
    """Config adoption and the MoA restore: back to a route this process ran, listed or not."""
    monkeypatch.setattr(model_skew, "_SWITCH_MODULES", ("skew_same",))
    result = _result("moa", "preset")
    assert model_skew.resolve_pick(lambda: result, listed_only=False) is result

    def resolve():
        with contextlib.suppress(ImportError):
            importlib.import_module("skew_consumer")
        return result
    with pytest.raises(model_skew.RestartPending, match="skew_consumer"):
        model_skew.resolve_pick(resolve, listed_only=False)


def test_a_direct_save_is_refused_up_front_too(updated_checkout, monkeypatch):
    """The auxiliary slots save without resolving a pick first."""
    model_skew._remember((False, False), _payload())
    monkeypatch.setattr(model_skew, "_SWITCH_MODULES", ("skew_consumer",))
    with pytest.raises(model_skew.RestartPending, match="skew_consumer"):
        model_skew.require_listed("anthropic", "claude-b")


def test_a_commit_logs_the_optional_step_it_had_to_skip(updated_checkout, caplog):
    with model_skew.stale_code_guard(), contextlib.suppress(ImportError):
        importlib.import_module("skew_consumer")
    assert "skew_consumer" in caplog.text


def test_a_file_that_cannot_be_compared_counts_as_changed(updated_checkout, monkeypatch):
    def no_git(*_a, **_k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(code_skew.subprocess, "run", no_git)
    with code_skew.booted_code_only() as refused, pytest.raises(code_skew.StaleImportRefused):
        importlib.import_module("skew_same")
    assert refused == ["skew_same"]


def test_a_warm_up_the_update_overtakes_never_loads_new_code(updated_checkout, monkeypatch):
    monkeypatch.setattr(model_skew, "_SWITCH_MODULES", ("skew_same", "skew_consumer"))
    assert model_skew.load_switch_modules() == ["skew_consumer"]
    assert "skew_consumer" not in sys.modules and "skew_same" in sys.modules


# ── warm-up ──


def test_warm_up_builds_every_profile_and_what_the_clients_ask_for(builds):
    opened = []

    @contextlib.contextmanager
    def scope(name):
        opened.append(name)
        if name == "broken":
            raise OSError("unreadable profile")
        yield
    model_skew.warm_up([lambda: scope("broken"), lambda: scope("ok")])
    assert opened == ["broken", "broken", "ok", "ok"]
    assert [(b["explicit_only"], b["include_unconfigured"]) for b in builds] == [(True, False), (False, False)]


def test_warm_up_rebuilds_a_list_whose_entitlement_was_still_pending(monkeypatch, update_lands):
    from hermes_cli import inventory

    settled = threading.Event()
    prewarm = threading.Thread(target=settled.wait, daemon=True)
    prewarm.start()
    monkeypatch.setattr(inventory, "_pricing_prewarm_threads", {("home", ()): prewarm})

    def build(_ctx, **_flags):
        payload = _payload()
        if not settled.is_set():
            payload["providers"][0].update(free_tier_pending=True, unavailable_models=["claude-a", "claude-b"])
            settled.set()
        return payload
    monkeypatch.setattr(inventory, "build_model_options_payload", build)
    model_skew.warm_up([contextlib.nullcontext])
    update_lands()
    row = model_skew.model_options(_context(), explicit_only=True)["providers"][0]
    assert "unavailable_models" not in row


def test_warm_up_stops_once_the_code_is_stale(builds, update_lands):
    update_lands()
    model_skew.warm_up([contextlib.nullcontext])
    assert builds == []


def test_every_warmed_module_exists():
    for name in model_skew._SWITCH_MODULES:
        importlib.import_module(name)


def test_start_warm_up_never_raises():
    def scopes():
        raise OSError("no profiles directory")
    thread = model_skew.start_warm_up(scopes)
    thread.join(timeout=30)
    assert not thread.is_alive()
