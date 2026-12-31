"""#61634: ``ultra`` is Hermes-internal and every wire clamps it; the display label used by the
effort pickers and ``/reasoning`` status must say what the route really sends."""
from agent.reasoning_effort import effort_display_label




def test_supported_level_label_is_the_level_itself():
    assert effort_display_label("max", "openai-codex", "gpt-5.6-sol") == "max"
    assert effort_display_label("high", None, None) == "high"
    assert effort_display_label("", None, None) == ""


def test_codex_app_server_sends_ultra_verbatim_only_where_the_model_reaches_max():
    assert effort_display_label("ultra", "openai-codex", "gpt-5.6-sol", "codex_app_server") == "ultra"
    assert effort_display_label("ultra", "openai-codex", "gpt-5.6-sol").startswith("ultra (sends max")
    assert effort_display_label("ultra", "openai-codex", "gpt-5.5", "codex_app_server").startswith("ultra (sends xhigh")


def test_grok_5_beta_xhigh_folds_to_max_in_labels_and_session_wire():
    """grok-5-beta needs no xhigh on the wire: labels and session info must say max, like the transport."""
    from gateway.session_local import effort_fields

    assert effort_display_label("xhigh", "xai-oauth", "grok-5-beta") == "xhigh (sends max on this route)"
    assert effort_display_label("max", "xai", "grok-5-beta") == "max"
    assert effort_display_label("ultra", "xai-oauth", "grok-5-beta") == "ultra (sends max on this route)"
    info = effort_fields(
        {"enabled": True, "effort": "xhigh"}, "", "grok-5-beta", "xai-oauth",
        "https://api.x.ai/v1", "codex_responses",
    )
    assert (info["reasoning_effort"], info["reasoning_effort_wire"]) == ("xhigh", "max")


def test_grok_46_label_reports_its_real_xhigh_ceiling():
    assert effort_display_label("max", "xai-oauth", "grok-4.6") == "max (sends xhigh on this route)"
    assert effort_display_label("xhigh", "xai-oauth", "grok-4.5") == "xhigh (sends high on this route)"


def test_xai_route_detection_by_host_and_verbatim_none():
    """A custom provider on the xAI host uses the same vocabulary as xai/xai-oauth; none stays none."""
    from agent.reasoning_effort import route_effort

    assert effort_display_label("xhigh", "custom", "grok-5-beta", None, "https://api.x.ai/v1") == (
        "xhigh (sends max on this route)"
    )
    assert route_effort("xhigh", "custom", "grok-5-beta", None, "https://api.x.ai/v1") == "max"
    assert route_effort("none", "xai-oauth", "grok-5-beta") == "none"
    assert effort_display_label("none", "xai-oauth", "grok-5-beta") == "none"


def test_chat_completions_clamp_keeps_explicit_none_on_xai_routes():
    """A chat-completions request to the xAI host keeps thinking off instead of escalating it to low."""
    from agent.reasoning_effort import clamp_chat_reasoning

    cfg = {"enabled": True, "effort": "none"}
    assert clamp_chat_reasoning(cfg, "grok-5-beta", "https://api.x.ai/v1") == cfg
