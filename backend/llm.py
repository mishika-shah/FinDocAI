"""One shared client for any OpenAI-compatible chat endpoint (OpenAI, Ollama, LM Studio, ...)."""
import hashlib
import json
import threading
import urllib.request

from . import config

_lock = threading.Lock()
_cache = None


def enabled():
    return bool(config.LLM_URL and config.LLM_MODEL)


def _cache_path():
    return config.STORAGE_DIR / "llm_cache.json"


def _load():
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(_cache_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _cache = {}
    return _cache


def _save():
    try:
        config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path().write_text(json.dumps(_load()), encoding="utf-8")
    except OSError:
        pass


def chat(system, user, cache_tag=None, max_tokens=None):
    """Send one request at temperature 0. With cache_tag, identical requests are answered from disk."""
    key = None
    if cache_tag:
        key = hashlib.sha256("\x00".join((config.LLM_MODEL, cache_tag, system, user)).encode()).hexdigest()
        with _lock:
            hit = _load().get(key)
        if hit is not None:
            return hit
    payload = {"model": config.LLM_MODEL, "temperature": 0,
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if max_tokens:
        payload["max_tokens"] = max_tokens
    headers = {"Content-Type": "application/json"}
    if config.LLM_KEY:
        headers["Authorization"] = "Bearer " + config.LLM_KEY
    request = urllib.request.Request(config.LLM_URL, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=config.LLM_TIMEOUT) as response:
        text = json.load(response)["choices"][0]["message"]["content"].strip()
    if key:
        with _lock:
            _load()[key] = text
            if len(_load()) % 25 == 0:
                _save()
    return text


def flush():
    with _lock:
        _save()
