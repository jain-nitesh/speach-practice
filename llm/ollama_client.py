"""REST wrapper for Ollama API."""

import base64
import requests

from config import OLLAMA_URL, OLLAMA_MODEL, OLLAMA_VISION_MODEL


def is_ollama_available() -> bool:
    """Check if Ollama is running and reachable."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def is_vision_model_available() -> bool:
    """Check if the vision model is pulled in Ollama."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        if r.status_code != 200:
            return False
        models = [m["name"] for m in r.json().get("models", [])]
        return any(OLLAMA_VISION_MODEL in m for m in models)
    except Exception:
        return False


def generate(prompt: str, system: str = "", model: str = OLLAMA_MODEL,
             timeout: int = 120) -> str:
    """Send a prompt to Ollama and return the response text."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    if system:
        payload["system"] = system

    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json=payload,
            timeout=timeout,
        )
        r.raise_for_status()
        return r.json().get("response", "")
    except requests.ConnectionError:
        return "[Error: Cannot connect to Ollama. Is it running?]"
    except requests.Timeout:
        return "[Error: Ollama request timed out]"
    except Exception as e:
        return f"[Error: {e}]"


def generate_with_images(
    prompt: str,
    images: list[bytes],
    system: str = "",
    model: str = OLLAMA_VISION_MODEL,
    timeout: int = 180,
) -> str:
    """Send a prompt with images to a vision-capable Ollama model.

    Args:
        prompt: Text prompt describing what to analyze.
        images: List of JPEG/PNG image bytes.
        system: Optional system prompt.
        model: Vision model name (default from config).
        timeout: Request timeout in seconds.
    """
    images_b64 = [base64.b64encode(img).decode("utf-8") for img in images]

    payload = {
        "model": model,
        "prompt": prompt,
        "images": images_b64,
        "stream": False,
    }
    if system:
        payload["system"] = system

    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json=payload,
            timeout=timeout,
        )
        r.raise_for_status()
        return r.json().get("response", "")
    except requests.ConnectionError:
        return "[Error: Cannot connect to Ollama. Is it running?]"
    except requests.Timeout:
        return "[Error: Vision model request timed out — try fewer frames or a smaller model]"
    except Exception as e:
        return f"[Error: {e}]"
