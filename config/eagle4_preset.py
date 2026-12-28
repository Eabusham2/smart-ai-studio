"""Desktop catalog entry for an explicitly connected EAGLE-4 server, not local weights."""

EAGLE4_MODEL_ID = "eagle4_server"


def eagle4_preset():
    # Deliberately no repo_id/model_path: Studio must not download a target or
    # select another backend when this URL has not been explicitly configured.
    return {
        "id": EAGLE4_MODEL_ID, "key": EAGLE4_MODEL_ID,
        "name": "EAGLE-4 server", "short_name": "EAGLE-4 server",
        "model_type": "text", "type": "text", "backend": "eagle4",
        "controller_runtime": "eagle4", "eagle4_server": True, "inference_only": True,
        "input_modalities": ["text"], "tag": "EAGLE-4 server",
        "precision": "Server-defined", "base_params": "server model", "est_speed": "Not measured",
        "max_context": 0, "vram": "Managed by the server", "accent": "#38bdf8",
    }
