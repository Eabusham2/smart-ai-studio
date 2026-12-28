"""Inert parsing for native Qwen/Bonsai function calls and a bounded hybrid form.

No eval, literal_eval, code execution, or guessing missing argument values.
The existing selection, allowlist and dispatch checks still own execution.
"""
import json
import re

_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
_JSON = json.JSONDecoder()
# Native XML lacks argument types. Keep text verbatim except known numeric,
# boolean, and structured values; typed JSON is preferred for other arguments.
_TYPED = frozenset({"width", "height", "frames", "fps", "duration_seconds", "seed", "steps",
                    "count", "limit", "top_k", "max_results", "reference_media", "prompts",
                    "arguments", "paths", "options"})


def _skip(source, pos):
    return pos + len(source[pos:]) - len(source[pos:].lstrip())


def parse_function_call(source, start=0):
    """Return (canonical payload, end offset) before the outer closing tag."""
    match = re.match(r"<function=(" + _IDENTIFIER + r")\s*([>(])", source[start:])
    if not match:
        return None
    name, flavor = match.groups()
    pos = _skip(source, start + match.end())
    args = {}
    if flavor == ">":
        while not source.startswith("</function>", pos):
            param = re.match(r"<parameter=(" + _IDENTIFIER + r")>", source[pos:])
            if not param or param.group(1) in args:
                return None
            key = param.group(1)
            begin = pos + param.end()
            end = source.find("</parameter>", begin)
            if end < 0:
                return None
            value = source[begin:end]
            if value.startswith("\r\n"):
                value = value[2:]
            elif value.startswith("\n"):
                value = value[1:]
            if value.endswith("\r\n"):
                value = value[:-2]
            elif value.endswith("\n"):
                value = value[:-1]
            if key in _TYPED:
                try:
                    value = json.loads(value)
                except ValueError:
                    return None
            args[key] = value
            pos = _skip(source, end + len("</parameter>"))
        pos += len("</function>")
    else:
        # Observed Bonsai hybrid: <function=generate_image(prompt="...",
        # width: 1280, height: 800}</tool_call>. Accept only explicit named
        # JSON values, not expressions, positional args, or incomplete calls.
        while pos < len(source) and source[pos] not in ")}":
            param = re.match(r"(" + _IDENTIFIER + r")\s*[:=]\s*", source[pos:])
            if not param or param.group(1) in args:
                return None
            key = param.group(1)
            try:
                value, end = _JSON.raw_decode(source, pos + param.end())
            except ValueError:
                return None
            args[key] = value
            pos = _skip(source, end)
            if pos < len(source) and source[pos] == ",":
                pos = _skip(source, pos + 1)
                if pos >= len(source) or source[pos] in ")}":
                    return None
            else:
                break
        if pos >= len(source) or source[pos] not in ")}":
            return None
        pos = _skip(source, pos + 1)
        if source.startswith(">", pos):
            pos = _skip(source, pos + 1)
        if source.startswith("</function>", pos):
            pos = _skip(source, pos + len("</function>"))
    return {"name": name, "arguments": args}, pos
