"""Recognize printed environment mappings without rewriting Python source listings."""

import re
import shlex
from collections.abc import Callable, Iterator


# The same bytes are valid Python statements. Only relax source detection for
# direct script runs, not file readers, inline Python, pipelines or source dumps.
_PYTHON = re.compile(r"python(?:\d+(?:\.\d+)?)?(?:\.exe)?", re.IGNORECASE)
_SOURCE_WORD = re.compile(r"(?:^|[._-])(?:cat|source|src|code|file|files)(?:[._-]|$)", re.IGNORECASE)


def _script_output(command: str | None) -> bool:
    if not isinstance(command, str):
        return False
    command = re.sub(r"[ \t]+2>[ \t]*(?:/dev/null|(?i:NUL))[ \t]*\Z", "", command)
    if re.search(r"[|;&<>`\r\n]", command):
        return False
    try:
        args = iter(shlex.split(command.replace("\\", "/")))
    except ValueError:
        return False
    program = _program(args)
    if not _PYTHON.fullmatch(program.rsplit("/", 1)[-1]):
        return False
    script = _script_arg(args)
    return (
        script.endswith(".py") and not _SOURCE_WORD.search(script.rsplit("/", 1)[-1])
        and not any(arg.endswith(".py") or _SOURCE_WORD.search(arg) for arg in args)
    )


def _program(args: Iterator[str]) -> str:
    assignments = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
    program = next((arg for arg in args if not assignments.match(arg)), "")
    if program.rsplit("/", 1)[-1] != "env":
        return program
    for arg in args:
        if arg in ("-u", "--unset", "-C", "--chdir"):
            next(args, None)
        elif arg in ("-", "-i", "--ignore-environment", "--") or assignments.match(arg):
            continue
        elif not arg.startswith(("--unset=", "--chdir=")):
            return arg
    return ""


def _script_arg(args: Iterator[str]) -> str:
    for arg in args:
        if arg == "--":
            return next(args, "")
        if arg in ("-W", "-X", "--check-hash-based-pycs"):
            next(args, None)
        elif not re.fullmatch(r"-[bBdEiIOPqRsSuvx]+|-[WX].+", arg):
            # In particular, never mistake a -c/-m argument for a script path.
            return "" if arg.startswith("-") else arg
    return ""


# Bound the lookback even on a single very long output line. A label is not
# a suffix match on a variable, attribute, keyword argument or other call.
_LABEL = re.compile(r"(?:^|:)[ \t]*(?:env|rows)=\Z", re.MULTILINE)
_WRAPPER = re.compile(r"(?:^|:)[ \t]*(?:(?:env|rows)=)?(?:mappingproxy|ChainMap|defaultdict|OrderedDict)\Z", re.MULTILINE)


def _source_start(text: str, token: re.Match, runtime: bool) -> bool:
    pos = token.start()
    if runtime:
        pattern = _WRAPPER if token[0] == "(" else _LABEL
        if pattern.search(text, max(0, pos - 64), pos):
            return False
    end = pos
    while end and text[end - 1].isspace():
        end -= 1
    prev = text[max(0, end - 16):end]
    if token[0] == "environ({":
        return prev.endswith(".") and end == pos  # qualified call
    return bool(re.search(r"(?<!=)=$|\\$|\b(?:return|yield)$", prev)
                or (token[0] == "(" and re.search(r"\w$", prev)))


# Scan complete quoted atoms, so braces or commas in values cannot change
# the nesting level. Other JSON/Python scalars need no special treatment.
_MAPPING_STRING = r"'(?:\\.|[^'\\\r\n])*'|\"(?:\\.|[^\"\\\r\n])*\""
_MAPPING_KEY = r"['\"][A-Za-z_][A-Za-z0-9_]*['\"]\s*:"
_MAPPING_FIELD = re.compile(rf"\s*{_MAPPING_KEY}")
_MAPPING_CLOSE = re.compile(r"['\"][ \t]*,?\s*\}")
_TERMINAL_MAPPING_TOKEN = re.compile(
    r"(?P<start>\benviron\(\{|[{(\[])"
    rf"|(?P<key>['\"][A-Z_][A-Z0-9_]*['\"])\s*:\s*(?P<value>{_MAPPING_STRING})"
    rf"|{_MAPPING_STRING}|[}})\]]"
    r"|(?P<partial>'(?:\\.|[^'\\\r\n])*\\?|\"(?:\\.|[^\"\\\r\n])*\\?)(?=\r?$)"
    # The collector may have cut through a quoted value before redaction.
    # Consume the orphaned tail up to the first complete field on that line.
    r"|(?P<notice>\n\n\.\.\. \[OUTPUT TRUNCATED - [^\n]+\] \.\.\.\n\n)"
    rf"(?P<tail>[^\n]*?)(?={_MAPPING_KEY}|$)",
    re.MULTILINE,
)


# Only a direct item of OrderedDict([...]) is a key/value pair. Never treat
# arbitrary two-tuples (e.g. argument lists) as mappings.
_ORDERED_ITEM = re.compile(
    rf"\(\s*(?P<key>{_MAPPING_STRING})\s*,\s*(?P<value>{_MAPPING_STRING})\s*\)"
)


_ORDERED_CLOSE = re.compile(r"['\"]\)\]\)")
_ORDERED_OPEN = re.compile(r"(?<![.\w])OrderedDict\(\[\Z")


_SEPARATOR = re.compile(r",[ \t]*\Z")


def _ordered_tail(tail: str, sensitive: Callable) -> str | None:
    # Prefer the last closer: the clipped string may itself contain a closer.
    close = next(reversed(list(_ORDERED_CLOSE.finditer(tail))), None)
    if not close:
        return None
    # Keep only a contiguous suffix of complete items, with the original
    # separators, and never treat unrelated tuples after the close as fields.
    end = close.end() - 2
    parts = [tail[end:]]
    for item in reversed(list(_ORDERED_ITEM.finditer(tail, 0, end))):
        gap = tail[item.end():end]
        if gap and not _SEPARATOR.fullmatch(gap):
            break
        value = item["value"]
        if sensitive(item["key"][1:-1], value[1:-1]):
            value = value[0] + "***" + value[-1]
        parts.append(tail[item.start():item.start("value")] + value + tail[item.end("value"):end])
        end = item.start()
    sep = _SEPARATOR.search(tail, 0, end)
    return ("***" if end else "") + (sep[0] if sep else "") + "".join(reversed(parts))


def _clipped_tail(text: str, token: re.Match, depth: int, ordered: bool, sensitive: Callable) -> tuple[int, str]:
    tail = token["tail"]
    if ordered and (items := _ordered_tail(tail, sensitive)):
        return int(bool(_MAPPING_FIELD.match(text, token.end()))), items
    if _MAPPING_FIELD.match(text, token.end()):
        return 1, "***" if tail else ""
    if not depth:
        # A log preamble may put the opening brace in the gap. Recover on
        # evidence of a mapping, not prose. A closer can be escaped in the
        # value: discard the whole orphan, not just up to the first quote.
        closing = _MAPPING_CLOSE.search(text, token.start("tail"), token.end() + 128)
        if not closing or closing.start() >= token.end():
            return 0, tail
    return 0, "***" if tail else ""


def _open_item(text: str, token: re.Match, depth: int, item_depths: list[int]) -> re.Match | None:
    if token[0] == "[" and _ORDERED_OPEN.search(text, max(0, token.start() - len("OrderedDict(")), token.end()):
        item_depths.append(depth)
    if token[0] == "(" and item_depths and depth == item_depths[-1] + 1:
        return _ORDERED_ITEM.match(text, token.start())
    return None


def redact_terminal_mappings(text: str, command: str | None, sensitive: Callable[[str, str], bool]) -> str:
    runtime = _script_output(command)
    parts = []
    cursor = depth = 0
    source = False
    item_depths = []
    for token in _TERMINAL_MAPPING_TOKEN.finditer(text):
        if token["start"]:
            if not depth:
                source = _source_start(text, token, runtime)
            depth += 2 if token[0] == "environ({" else 1
            item = _open_item(text, token, depth, item_depths) if runtime and not source else None
            if not item:
                continue
            token = item
        elif token[0] in ("}", "]", ")"):
            if item_depths and depth == item_depths[-1]:
                item_depths.pop()
            depth = max(0, depth - 1)
            continue
        elif token["notice"]:
            ordered = runtime and (not depth or bool(item_depths))
            depth, tail = _clipped_tail(text, token, depth, ordered, sensitive)
            item_depths.clear()
            source = False
            parts.extend((text[cursor:token.start("tail")], tail))
            cursor = token.end()
            continue
        elif not depth or source:
            continue
        elif token["partial"]:
            if text.startswith("\n\n... [OUTPUT TRUNCATED - ", token.end()):
                parts.extend((text[cursor:token.start() + 1], "***"))
                cursor = token.end()
            continue
        elif not token["key"]:
            continue
        if sensitive(token["key"][1:-1], token["value"][1:-1]):
            parts.extend((text[cursor:token.start("value") + 1], "***"))
            cursor = token.end("value") - 1
    return "".join(parts) + text[cursor:] if parts else text
