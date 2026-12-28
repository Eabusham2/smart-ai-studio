"""Explicit desktop commands; ordinary chat always belongs to the model."""


def split_command(message):
    """Match a whole slash-command name, preserving the user's argument text."""
    parts = str(message or "").strip().split(None, 1)
    if not parts or not parts[0].startswith("/"):
        return "", ""
    return parts[0].casefold(), parts[1] if len(parts) == 2 else ""


def is_learning_command(message):
    return split_command(message)[0] == "/learn"


def direct_tool_command(message):
    """Only explicit, previously supported slash commands bypass generation.

    Return (tool, arguments, usage_error), or None for ordinary chat.
    """
    command, argument = split_command(message)
    if command in {"/image", "/draw"}:
        if not argument.strip():
            return "generate_image", {}, f"Usage: {command} <image prompt>"
        return "generate_image", {"prompt": argument.strip()}, None
    if command == "/export":
        if argument:
            return "export_chat_history", {}, "Usage: /export"
        return "export_chat_history", {}, None
    return None
