"""Ollama integration for embeddings and chat."""

import hashlib
import re

import httpx
import numpy as np

from . import config as C

DIM = 256


def _fake_embed(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype="float32")

    for w in re.findall(r"[a-z]+", text.lower()):
        if len(w) < 3:
            continue

        idx = int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM
        v[idx] += 1.0

    return v


def embed(texts: list[str]) -> np.ndarray:
    """Generate L2-normalised embeddings."""

    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])

    else:
        r = httpx.post(
            f"{C.OLLAMA_URL}/api/embed",
            json={
                "model": C.EMBED_MODEL,
                "input": texts
            },
            timeout=120
        )

        r.raise_for_status()

        m = np.array(
            r.json()["embeddings"],
            dtype="float32"
        )

    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1

    return m / n


def chat(system: str, user: str) -> str:
    """Generate a response using the configured Ollama model."""

    if C.FAKE_MODELS:
        return "[fake-llm] " + user[-200:]

    r = httpx.post(
        f"{C.OLLAMA_URL}/api/chat",
        timeout=180,
        json={
            "model": C.CHAT_MODEL,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_ctx": 4096
            },
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
        },
    )

    r.raise_for_status()

    return r.json()["message"]["content"].strip()
