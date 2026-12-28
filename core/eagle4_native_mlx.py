"""Feature report for native MLX. No weights, runtimes or remote services are probed."""


def native_mlx_status(model_info=None):
    info = model_info or {}
    reason = ("Bonsai's verified MTP head is not an EAGLE-4 drafter. "
              if info.get("bonsai25_mtp") else "")
    return {"available": False, "backend": "mlx", "mode": "eagle4",
            "message": reason + "Studio has no native MLX EAGLE-4 runner. "
                       "Local GGUF EAGLE-4 requires a separate supported Qwen3.8-27B target and draft."}
