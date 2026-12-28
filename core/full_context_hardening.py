"""Preserve complete requested chat history until the real model context boundary.

The historical Pro prompt packer reduced the usable history window based on transient
free-RAM thresholds and then silently kept only the newest turns. That changes the
information available to the model. Native templates keep their existing warning
filters; Strata receives the original structured messages. Neither path drops
history for memory pressure. Capacity-triggered awake consolidation runs through the
normal solve wrappers before generation; the MLX backend remains the final model/user
output-cap authority.
"""
from __future__ import annotations

from core.context_memory import is_studio_status
from core.tool_transcript import project_model_turn


def structured_server_prompt(controller, prompt, history):
    # The server owns its chat template. Never guess or wrap this a second time.
    messages = []
    archive_prepare = getattr(controller, 'prepare_archive_prompt', None)
    has_image_support = (callable(archive_prepare) and
                         callable(getattr(controller, 'supports_media_input', None)) and
                         controller.supports_media_input('image'))
    for turn in (history or []):
        if is_studio_status(turn):
            continue
        row = project_model_turn(turn)
        # Preserve only actual archive records, not arbitrary model-generated paths.
        if has_image_support and isinstance(turn.get('media'), dict):
            media = turn['media']
            if media.get('kind') != 'image':
                raise ValueError('The selected OpenVINO VLM cannot ingest the archived audio/video attachment.')
            if not isinstance(media.get('path'), str) or not media['path']:
                raise ValueError('Archived image path is missing.')
            row['image_path'] = media['path']
        messages.append(row)
    if (not messages or messages[-1].get("role") != "user"
            or messages[-1].get("content") != prompt):
        messages.append({"role": "user", "content": prompt})
    return archive_prepare(messages) if has_image_support else controller.prepare_chat_prompt(messages)


def install(cls) -> None:
    if getattr(cls, "_full_context_hardening_installed", False):
        return

    def full_history_prompt(self, prompt, history=None):
        controller = getattr(self, "controller_backend", None)
        if getattr(controller, "runtime", None) in {"eagle4", "qwen4_server"}:
            return structured_server_prompt(controller, prompt, history)
        if (getattr(controller, "runtime", None) == "strata"
                or (getattr(controller, "runtime", None) == "prism_speculative"
                    and getattr(controller, "recurrent_source_runtime", None) == "strata"
                    and callable(getattr(controller, "prepare_chat_prompt", None)))):
            # Strata owns the chat template. Preserve the structured conversation
            # before the legacy native-only whitespace/warning filters below.
            # Collapsible UI metadata stays local; the model's own prior
            # reasoning and real tool content remain in the prompt.
            messages = [project_model_turn(turn)
                        for turn in (history or []) if not is_studio_status(turn)]
            if (not messages or messages[-1].get("role") != "user"
                    or messages[-1].get("content") != prompt):
                messages.append({"role": "user", "content": prompt})
            return controller.prepare_chat_prompt(messages)

        owners = {"mlx": "mlx_backend", "controller": "controller_backend",
                  "gguf": "gguf_backend", "bitnet": "bitnet_backend"}
        selected = getattr(self, owners.get(getattr(self, "active_backend", None), "mlx_backend"), None)
        if getattr(selected, "publisher_chat_template", False) is True:
            # Native Bonsai must receive its actual publisher template, including
            # structured history and generation marker. Template failure is a
            # real request error, never an excuse to guess raw ChatML.
            return structured_server_prompt(selected, prompt, history)
        tok = getattr(selected, "tokenizer", None) or getattr(self, "tokenizer", None)
        messages = []
        for turn in (history or []):
            if is_studio_status(turn):
                continue
            role = str(turn.get("role", "user"))
            content = str(project_model_turn(turn).get("content", "")).strip()
            if not content:
                continue
            # Preserve the old protection against feeding product warning UI text back
            # into the model. This is not user conversation content.
            if role == "assistant" and ("weights are not currently loaded" in content or "Click '⬇️ Download" in content):
                continue
            messages.append({"role": role, "content": content})
        if not messages or messages[-1]["role"] != "user" or messages[-1]["content"] != prompt:
            messages.append({"role": "user", "content": prompt})

        if tok is not None and hasattr(tok, "apply_chat_template"):
            try:
                runtime = str(getattr(selected, "runtime", "") or "").lower()
                vlm_chat = (getattr(selected, "_vlm_loader", None) is not None
                            or runtime.startswith("mlx")
                            or runtime in {"jang_vlm", "jang-vlm", "repo_mlx_vlm"})
                options = {"tokenize": False, "add_generation_prompt": True}
                # The built-in Bonsai 2.5 desktop chat is a reasoning chat.
                # mlx-vlm's helper otherwise defaults to disabling thinking.
                if vlm_chat and (getattr(selected, "model_info", None) or {}).get("bonsai25_mtp"):
                    options["enable_thinking"] = True
                try:
                    rendered = tok.apply_chat_template(messages, **options)
                except TypeError:
                    if "enable_thinking" not in options:
                        raise
                    options.pop("enable_thinking")
                    rendered = tok.apply_chat_template(messages, **options)
                if vlm_chat and isinstance(rendered, str):
                    # The tokenizer has already rendered the entire history.
                    # Without this marker the VLM runtime wraps that chat as
                    # one user message, replacing its assistant/thinking
                    # prefix with a second (usually non-thinking) template.
                    from core.local_api_engine import FormattedPrompt
                    return FormattedPrompt(rendered, api_request=False)
                return rendered
            except Exception:
                pass

        packed = []
        for item in messages:
            packed.append(
                f"<|im_start|>{item.get('role', 'user')}\n"
                f"{item.get('content', '')}<|im_end|>\n"
            )
        packed.append("<|im_start|>assistant\n")
        return "".join(packed)

    def context_safe_chat(self, messages, **kwargs):
        """Use solve() so direct chat callers get the same capacity consolidation as GUI/CLI."""
        if not messages:
            return "", []
        active = list(messages)
        last_user_prompt = str(active[-1].get("content", ""))
        history = list(active[:-1])
        response, _metadata = self.solve(prompt=last_user_prompt, history=history, **kwargs)
        # solve()/awake hook may synchronously consolidate and mutate ``history``.
        return response, history + [active[-1]]

    cls._format_prompt_with_history = full_history_prompt
    cls.chat = context_safe_chat
    cls._full_context_hardening_installed = True
