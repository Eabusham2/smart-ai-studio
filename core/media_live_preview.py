"""Bounded previews of actual sampling state (never synthetic media)."""
from pathlib import Path
import math


class ImageSnapshot:
    def __init__(self, path, callback, *, kind="image", label="Sampling preview (latent projection)"):
        self.path, self.callback, self.kind, self.label = Path(path), callback, kind, label
        self.stamp = None

    def poll(self):
        if self.callback is None:
            return
        try:
            from PIL import Image
            stat = self.path.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
            if stamp == self.stamp or not stat.st_size:
                return
            with Image.open(self.path) as image:
                frame = image.convert("RGBA" if "A" in image.getbands() else "RGB")
            frame.thumbnail((768, 768))
            self.stamp = stamp
            self.callback({"kind": self.kind, "image": frame, "label": self.label})
        except (FileNotFoundError, OSError, ValueError):
            # Worker may still be writing this snapshot; retry on next poll.
            return


def latent_image(latents, *, video_layout=None, width=None, height=None):
    """Display an honest low-cost channel projection, not decoded pixels."""
    import numpy as np
    from PIL import Image
    shape = tuple(latents.shape)
    if len(shape) == 5 and video_layout:
        # Diffusers Wan uses B,C,T,H,W; CogVideoX uses B,T,C,H,W.
        count = shape[2] if video_layout == "bcthw" else shape[1]
        indices = sorted({0, count // 2, count - 1})
        frames = [latent_image(latents[:, :, i] if video_layout == "bcthw" else latents[:, i])
                  for i in indices]
        frames = [frame for frame in frames if frame is not None]
        if not frames:
            return None
        output = Image.new("RGB", (sum(frame.width for frame in frames), max(frame.height for frame in frames)))
        x = 0
        for frame in frames:
            output.paste(frame, (x, 0))
            x += frame.width
        return output
    if len(shape) == 3 and width and height:
        # Packed sequence of image latents: solve the actual token-grid shape
        # closest to the requested aspect ratio, rather than inventing pixels.
        n = shape[1]
        candidates = [(r, n // r) for r in range(1, math.isqrt(n)+1) if n % r == 0]
        candidates += [(c, r) for r, c in candidates]
        if not candidates:
            return None
        rows, cols = min(candidates, key=lambda pair: abs(pair[1] / pair[0] - width / height))
        latents = latents[0, :, :3].reshape(rows, cols, -1)
    elif len(shape) == 4:
        latents = latents[0, :3].transpose(0, 1).transpose(1, 2) if hasattr(latents, "detach") else np.moveaxis(np.asarray(latents)[0, :3], 0, -1)
    else:
        return None
    if hasattr(latents, "shape") and len(latents.shape) == 3:
        # Don't read a full high-resolution accelerator tensor to the host.
        sy = max(1, math.ceil(latents.shape[0] / 512))
        sx = max(1, math.ceil(latents.shape[1] / 512))
        latents = latents[::sy, ::sx, :]
    if hasattr(latents, "detach"):
        latents = latents.detach().float().cpu().numpy()
    array = np.asarray(latents, dtype=np.float32)
    if array.ndim != 3 or array.shape[-1] != 3 or not np.isfinite(array).all():
        return None
    # Bounded, explicitly labelled latent RGB-channel visualization.
    scale = max(1e-6, float(np.percentile(np.abs(array), 99)))
    image = Image.fromarray(np.clip((array / scale + 1) * 127.5, 0, 255).astype("uint8"))
    image.thumbnail((512, 512))
    return image

