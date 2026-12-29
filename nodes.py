import base64
import io
import ipaddress
import os
import re
import time
import uuid
from typing import Any
from urllib.parse import urlparse

import numpy as np
import requests
from PIL import Image

try:
    import torch
except ImportError:  # pragma: no cover - allows syntax/unit check outside ComfyUI venv
    torch = None

try:
    import folder_paths
except ImportError:  # pragma: no cover - outside ComfyUI runtime
    folder_paths = None

OFFICIAL_BASE_URL = "https://orvado.dev/v1"
ALLOWED_API_HOSTS = frozenset({"orvado.dev", "api.orvado.dev"})
# Orvado's own hosts plus the one Cloudflare R2 account that stores finished videos.
# Shared suffixes such as ".r2.dev" are not listed: anyone can publish a bucket there.
ALLOWED_MEDIA_HOSTS = frozenset({
    "orvado.dev",
    "4d5da285f21c4b624408ec0537fb9b68.r2.cloudflarestorage.com",
})
ALLOWED_MEDIA_HOST_SUFFIX = ".orvado.dev"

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


def _resolve_base_url() -> str:
    """Return the official Orvado API base URL, or an operator-configured env override."""
    raw = os.environ.get("ORVADO_BASE_URL", "").strip() or OFFICIAL_BASE_URL
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host:
        raise ValueError("ORVADO_BASE_URL must be a valid https URL.")
    if not os.environ.get("ORVADO_BASE_URL", "").strip() and host not in ALLOWED_API_HOSTS:
        raise ValueError("API base URL must target an official Orvado host.")
    return raw.rstrip("/")


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _validate_media_url(url: str) -> str:
    """Ensure media downloads only use HTTPS URLs on Orvado's service/storage hosts."""
    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host or _is_ip_literal(host):
        raise ValueError("Refusing to fetch media from non-HTTPS or IP-literal URL.")
    if parsed.username or parsed.password:
        raise ValueError("Refusing to fetch media URL containing embedded credentials.")

    extra_hosts = [
        h.strip().lower()
        for h in os.environ.get("ORVADO_ALLOWED_MEDIA_HOSTS", "").split(",")
        if h.strip()
    ]
    allowed = (
        host in ALLOWED_MEDIA_HOSTS
        or host.endswith(ALLOWED_MEDIA_HOST_SUFFIX)
        or host in extra_hosts
    )
    if not allowed:
        raise ValueError(f"Refusing to fetch media from untrusted host: {host}")
    return url.strip()


def _safe_output_path(model: str, task_id: str) -> str:
    """Resolve a sanitized MP4 path strictly inside ComfyUI's output directory."""
    if folder_paths is not None and hasattr(folder_paths, "get_output_directory"):
        out_dir = folder_paths.get_output_directory()
    else:
        out_dir = os.path.join(os.getcwd(), "output")
    os.makedirs(out_dir, exist_ok=True)
    real_out_dir = os.path.realpath(out_dir)

    safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", model)[:64] or "video"
    safe_task = re.sub(r"[^A-Za-z0-9_-]", "", task_id)[:64] or uuid.uuid4().hex[:16]
    filename = f"orvado_{safe_model}_{safe_task}.mp4"
    target = os.path.realpath(os.path.join(real_out_dir, filename))
    if os.path.commonpath([real_out_dir, target]) != real_out_dir:
        raise ValueError("Resolved output path escapes ComfyUI output directory.")
    return target


def _check_response_ok(resp: requests.Response, action: str) -> None:
    """Raise a concise error without echoing raw upstream response bodies."""
    if not resp.ok:
        raise RuntimeError(f"Orvado {action} request failed with HTTP {resp.status_code}.")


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
                "first_frame_url": ("STRING", {"default": ""}),
                "save_to_output": ("BOOLEAN", {"default": False}),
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
        first_frame_url: str = "",
        save_to_output: bool = False,
        max_wait_seconds: int = 300,
    ) -> tuple[str, str, str, float]:
        key = _resolve_api_key(api_key)
        base = _resolve_base_url()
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
        _check_response_ok(submit, "video submit")
        task = submit.json()
        task_id = str(task.get("id", ""))
        if not task_id:
            raise RuntimeError("Orvado video submit response did not include a task id.")

        deadline = time.monotonic() + max_wait_seconds
        poll_headers = {"Authorization": f"Bearer {key}"}
        while time.monotonic() < deadline:
            status = str(task.get("status", ""))
            if status == "completed":
                break
            if status == "failed":
                err_code = str((task.get("error") or {}).get("code") or "generation_failed")
                raise RuntimeError(f"Orvado video generation failed ({err_code}).")
            time.sleep(5)
            poll = requests.get(f"{base}/async/videos/{task_id}", headers=poll_headers, timeout=30)
            _check_response_ok(poll, "video poll")
            task = poll.json()

        if task.get("status") != "completed":
            raise TimeoutError(f"Timed out waiting for Orvado video task (status={task.get('status')}).")

        videos = (task.get("result") or {}).get("videos") or []
        if not videos or not videos[0].get("url"):
            raise RuntimeError("Orvado video task completed without a video URL.")

        video_url = _validate_media_url(str(videos[0]["url"]))
        cost_usd = float(task.get("final_cost_usd") or task.get("cost_usd") or 0.0)
        local_path = ""

        if save_to_output:
            local_path = _safe_output_path(model, task_id)
            dl = requests.get(video_url, timeout=120, allow_redirects=False)
            _check_response_ok(dl, "video download")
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
            },
        }

    def generate(
        self,
        model: str,
        prompt: str,
        size: str,
        quality: str,
        api_key: str = "",
    ) -> tuple[Any, str]:
        key = _resolve_api_key(api_key)
        base = _resolve_base_url()
        resp = requests.post(
            f"{base}/images/generations",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": model, "prompt": prompt, "size": size, "quality": quality, "n": 1},
            timeout=180,
        )
        _check_response_ok(resp, "image generation")
        data = resp.json().get("data") or []
        if not data:
            raise RuntimeError("Orvado image generation returned an empty data array.")

        item = data[0]
        image_url = str(item.get("url") or "")
        if item.get("b64_json"):
            raw = base64.b64decode(item["b64_json"])
        elif image_url:
            validated_url = _validate_media_url(image_url)
            img_resp = requests.get(validated_url, timeout=60, allow_redirects=False)
            _check_response_ok(img_resp, "image download")
            raw = img_resp.content
            image_url = validated_url
        else:
            raise RuntimeError("Orvado image response contained neither url nor b64_json.")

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
