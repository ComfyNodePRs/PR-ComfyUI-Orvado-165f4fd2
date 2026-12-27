import base64
import io
import os
import time
import uuid
from typing import Any

import numpy as np
import requests
from PIL import Image

try:
    import torch
except ImportError:  # pragma: no cover - allows syntax/unit check outside ComfyUI venv
    torch = None

DEFAULT_BASE_URL = "https://orvado.dev/v1"

VIDEO_MODELS = [
    "kling-4.0",
    "kling-4.0-flash",
    "kling-4.5-preview",
    "magi-2",
    "runway-gen-4.5",
    "runway-gen-4-turbo",
    "seedance-2.6",
    "seedance-2.6-flash",
    "seedance-2.5",
    "seedance-2.0",
    "seedance-2.0-fast",
    "seedance-2.0-mini",
]

IMAGE_MODELS = [
    "gpt-image-2.6-sunburst",
    "gpt-image-2.6-flare",
    "gpt-image-2.5-sunburst",
    "gpt-image-2.5-flare",
    "nano-banana-3",
    "nano-banana-pro",
    "nano-banana-2.1",
    "nano-banana-2",
    "nano-banana-2-lite",
]


def _resolve_api_key(api_key: str) -> str:
    key = (api_key or "").strip() or os.environ.get("ORVADO_API_KEY", "").strip()
    if not key:
        raise ValueError("Orvado API key is required (set api_key input or ORVADO_API_KEY env var).")
    return key


class OrvadoVideoGenerate:
    """Generate AI videos via Orvado's durable /v1/async/videos endpoint."""

    CATEGORY = "Orvado/Video"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "FLOAT")
    RETURN_NAMES = ("video_url", "local_path", "task_id", "cost_usd")
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": (VIDEO_MODELS, {"default": "kling-4.0"}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "duration": ("INT", {"default": 5, "min": 2, "max": 30, "step": 1}),
                "resolution": (["480p", "720p", "1080p", "4k"], {"default": "720p"}),
                "aspect_ratio": (["16:9", "9:16", "1:1", "4:3"], {"default": "16:9"}),
            },
            "optional": {
                "api_key": ("STRING", {"default": ""}),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
                "first_frame_url": ("STRING", {"default": ""}),
                "download_dir": ("STRING", {"default": ""}),
                "max_wait_seconds": ("INT", {"default": 300, "min": 30, "max": 1200}),
            },
        }

    def generate(
        self,
        model: str,
        prompt: str,
        duration: int,
        resolution: str,
        aspect_ratio: str,
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
        first_frame_url: str = "",
        download_dir: str = "",
        max_wait_seconds: int = 300,
    ) -> tuple[str, str, str, float]:
        key = _resolve_api_key(api_key)
        base = (base_url or DEFAULT_BASE_URL).rstrip("/")
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Idempotency-Key": f"comfyui-{uuid.uuid4()}",
        }
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "duration": duration,
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
        }
        if first_frame_url.strip():
            payload["first_frame"] = first_frame_url.strip()

        submit = requests.post(f"{base}/async/videos", headers=headers, json=payload, timeout=60)
        submit.raise_for_status()
        task = submit.json()
        task_id = str(task.get("id", ""))
        if not task_id:
            raise RuntimeError(f"Unexpected Orvado video response: {task}")

        deadline = time.monotonic() + max_wait_seconds
        poll_headers = {"Authorization": f"Bearer {key}"}
        while time.monotonic() < deadline:
            status = str(task.get("status", ""))
            if status == "completed":
                break
            if status == "failed":
                err = task.get("error") or {}
                raise RuntimeError(f"Orvado video failed (refunded if unbilled): {err}")
            time.sleep(5)
            poll = requests.get(f"{base}/async/videos/{task_id}", headers=poll_headers, timeout=30)
            poll.raise_for_status()
            task = poll.json()

        if task.get("status") != "completed":
            raise TimeoutError(f"Timed out waiting for Orvado task {task_id} (last status={task.get('status')})")

        videos = (task.get("result") or {}).get("videos") or []
        if not videos or not videos[0].get("url"):
            raise RuntimeError(f"Orvado task {task_id} completed without video URL: {task}")

        video_url = str(videos[0]["url"])
        cost_usd = float(task.get("final_cost_usd") or task.get("cost_usd") or 0.0)
        local_path = ""

        if download_dir.strip():
            os.makedirs(download_dir.strip(), exist_ok=True)
            local_path = os.path.join(download_dir.strip(), f"orvado_{model}_{task_id}.mp4")
            dl = requests.get(video_url, timeout=120)
            dl.raise_for_status()
            with open(local_path, "wb") as f:
                f.write(dl.content)

        return (video_url, local_path, task_id, cost_usd)


class OrvadoImageGenerate:
    """Generate AI images via Orvado's OpenAI-compatible /v1/images/generations endpoint."""

    CATEGORY = "Orvado/Image"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "image_url")
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": (IMAGE_MODELS, {"default": "gpt-image-2.6-sunburst"}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "size": (
                    ["1024x1024", "1536x1024", "1024x1536", "2048x2048", "3840x2160"],
                    {"default": "1024x1024"},
                ),
                "quality": (["auto", "low", "medium", "high"], {"default": "auto"}),
            },
            "optional": {
                "api_key": ("STRING", {"default": ""}),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
            },
        }

    def generate(
        self,
        model: str,
        prompt: str,
        size: str,
        quality: str,
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
    ) -> tuple[Any, str]:
        key = _resolve_api_key(api_key)
        base = (base_url or DEFAULT_BASE_URL).rstrip("/")
        resp = requests.post(
            f"{base}/images/generations",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": model, "prompt": prompt, "size": size, "quality": quality, "n": 1},
            timeout=180,
        )
        resp.raise_for_status()
        data = resp.json().get("data") or []
        if not data:
            raise RuntimeError(f"Empty image response from Orvado: {resp.text[:300]}")

        item = data[0]
        image_url = str(item.get("url") or "")
        if item.get("b64_json"):
            raw = base64.b64decode(item["b64_json"])
        elif image_url:
            img_resp = requests.get(image_url, timeout=60)
            img_resp.raise_for_status()
            raw = img_resp.content
        else:
            raise RuntimeError("Orvado image response contained neither url nor b64_json")

        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        arr = np.array(pil_img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr)[None,] if torch is not None else arr[None,]
        return (tensor, image_url)


NODE_CLASS_MAPPINGS = {
    "OrvadoVideoGenerate": OrvadoVideoGenerate,
    "OrvadoImageGenerate": OrvadoImageGenerate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OrvadoVideoGenerate": "Orvado Video Generate",
    "OrvadoImageGenerate": "Orvado Image Generate",
}
