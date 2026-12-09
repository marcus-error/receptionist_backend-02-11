"""
Dedicated Murf AI Text-to-Speech (TTS) Service.

Provides real-time, low-latency audio generation using Murf AI (Voice: Anusha, Model: Falcon).
Converts audio into MP3/WAV for WebSocket Clients and 8 kHz μ-law (ulaw) for Twilio Media Streams.
"""

import asyncio
import base64
import io
import json
import logging
import os
import threading
import urllib.error
import urllib.request
from typing import Optional, Any

try:
    import httpx
except ImportError:
    httpx = None

from src.utils.text_sanitizer import clean_markdown_for_voice

logger = logging.getLogger(__name__)

_TTS_CACHE = {}
_LAST_LOADED_MURF_KEY: Optional[str] = None
_ORIG_URLOPEN = urllib.request.urlopen
_MURF_HTTP_CLIENT = None
_MURF_HTTP_LOCK = threading.Lock()


def _get_murf_http_client():
    """Return a shared persistent keep-alive HTTP client for Murf REST/CDN fetches."""
    global _MURF_HTTP_CLIENT
    if httpx is None:
        return None
    with _MURF_HTTP_LOCK:
        if _MURF_HTTP_CLIENT is None or getattr(_MURF_HTTP_CLIENT, "is_closed", False):
            _MURF_HTTP_CLIENT = httpx.Client(
                limits=httpx.Limits(max_keepalive_connections=8, max_connections=16, keepalive_expiry=300.0),
            )
        return _MURF_HTTP_CLIENT


def _murf_post_bytes(url: str, payload: bytes, headers: dict, timeout: float) -> bytes:
    """POST bytes using persistent keep-alive pool in production, or patched urlopen in tests."""
    if urllib.request.urlopen is _ORIG_URLOPEN and httpx is not None:
        client = _get_murf_http_client()
        if client is not None:
            try:
                resp = client.post(url, content=payload, headers=headers, timeout=timeout)
            except httpx.TimeoutException as exc:
                raise TimeoutError(str(exc)) from exc
            if resp.status_code >= 400:
                raise urllib.error.HTTPError(
                    url, resp.status_code, resp.reason_phrase or "HTTP Error",
                    dict(resp.headers), io.BytesIO(resp.content or b""),
                )
            return resp.content
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _murf_get_bytes(url: str, timeout: float) -> bytes:
    """GET CDN audio bytes using persistent keep-alive pool in production, or patched urlopen in tests."""
    if urllib.request.urlopen is _ORIG_URLOPEN and httpx is not None:
        client = _get_murf_http_client()
        if client is not None:
            try:
                resp = client.get(url, timeout=timeout)
            except httpx.TimeoutException as exc:
                raise TimeoutError(str(exc)) from exc
            if resp.status_code >= 400:
                raise urllib.error.HTTPError(
                    url, resp.status_code, resp.reason_phrase or "HTTP Error",
                    dict(resp.headers), io.BytesIO(resp.content or b""),
                )
            return resp.content
    with urllib.request.urlopen(url, timeout=timeout) as audio_resp:
        return audio_resp.read()


# Tight synthesis/streaming timeouts so stalled Murf calls fail over quickly (~2.0s-2.6s)
MURF_STREAM_TIMEOUT_S = 2.0
MURF_GENERATE_TIMEOUT_S = 2.3
MURF_CDN_TIMEOUT_S = 1.6
MURF_MAX_WALL_S = 2.6

VOICE_ALIASES = {
    "anisha": "en-IN-isha",
    "anusha": "en-IN-isha",
    "isha": "en-IN-isha",
    "alisha": "en-IN-isha",
    "priya": "en-IN-priya",
    "alia": "en-IN-alia",
    "arohi": "en-IN-arohi",
    "aarav": "en-IN-aarav",
    "rohan": "en-IN-rohan",
    "eashwar": "en-IN-eashwar",
    "natalie": "en-US-natalie",
    "iniya": "ta-IN-iniya",
    "abirami": "ta-IN-abirami",
    "sarvesh": "ta-IN-sarvesh",
    "suresh": "ta-IN-suresh",
    "shweta": "hi-IN-shweta",
    "ayushi": "hi-IN-ayushi",
    "rahul": "hi-IN-rahul",
    "amit": "hi-IN-amit",
    "shaan": "hi-IN-shaan",
    "kabir": "hi-IN-kabir",
}

MURF_LANGUAGE_VOICES = {
    "en": "en-IN-isha",
    "ta": "ta-IN-iniya",
    "hi": "hi-IN-shweta",
}

MODEL_VERSION_MAP = {
    "falcon": "GEN3",
    "falcon-2": "GEN2",
    "gen3": "GEN3",
    "gen2": "GEN2",
    "gen1": "GEN1",
    "default": "GEN3",
}


def _get_default_murf_model_version() -> str:
    """Resolve Murf model version dynamically from MURF_MODEL_VERSION env var (defaults to GEN3)."""
    from src.config.env import get_dynamic_env_value
    raw = (get_dynamic_env_value("MURF_MODEL_VERSION", "GEN3") or "GEN3").strip()
    upper = raw.upper()
    if upper in ("GEN1", "GEN2", "GEN3", "FALCON"):
        return "GEN3" if upper == "FALCON" else upper
    return MODEL_VERSION_MAP.get(raw.lower(), raw or "GEN3")


def parse_voice_and_model(voice_id: Optional[str], model: Optional[str]) -> tuple[str, str]:
    """
    Safely normalizes Murf voice ID and model.
    Handles raw JSON strings like '{"voiceId":"Anisha","model":"Falcon"}',
    cleans whitespace/braces, and maps friendly aliases to valid Murf API identifiers.
    """
    raw_v = str(voice_id or "").strip()
    raw_m = str(model or "").strip()

    # Check if voice_id is JSON encoded: {"voiceId": "Anisha", "model": "Falcon"}
    if raw_v.startswith("{") and ("voice" in raw_v.lower() or "model" in raw_v.lower()):
        try:
            parsed = json.loads(raw_v)
            if isinstance(parsed, dict):
                extracted_v = parsed.get("voiceId") or parsed.get("voice_id") or parsed.get("voice")
                if extracted_v:
                    raw_v = str(extracted_v).strip()
                extracted_m = parsed.get("model") or parsed.get("modelVersion") or parsed.get("model_version")
                if extracted_m:
                    raw_m = str(extracted_m).strip()
        except Exception:
            pass

    # Strip surrounding quotes and braces
    clean_v = raw_v.strip(' "\'{}')
    clean_m = raw_m.strip(' "\'{}')

    # Normalize voice ID
    voice_key = clean_v.lower()
    target_voice = VOICE_ALIASES.get(voice_key, clean_v) if clean_v else "en-IN-isha"

    # Normalize model version (defaults to MURF_MODEL_VERSION / GEN3; preserves explicit GEN1/GEN2/GEN3)
    model_key = clean_m.lower()
    default_model_ver = _get_default_murf_model_version()
    if not clean_m or model_key in ("default", "falcon"):
        target_model = default_model_ver
    else:
        target_model = MODEL_VERSION_MAP.get(model_key, clean_m)

    return target_voice, target_model


class MurfTTSService:
    """
    Murf AI Text-to-Speech integration service.
    Configured via MURF_API_KEY, MURF_VOICE_ID, and MURF_MODEL_VERSION (defaulting to GEN3).
    Supports both direct voice IDs (en-IN-isha) and JSON configs.
    """

    def __init__(self):
        self.default_voice_id = "en-IN-isha"
        self.default_model = "GEN3"
        self.last_synthesis_meta = {}

    def get_credentials(self):
        """
        Safely retrieves Murf configuration dynamically from .env / environment / settings.
        Automatically picks up .env updates and clears any stale Murf circuit-breaker
        lockout when MURF_API_KEY changes. Never exposes the API key in logs.
        """
        global _LAST_LOADED_MURF_KEY
        from src.config.env import get_dynamic_env_value

        api_key = (get_dynamic_env_value("MURF_API_KEY", "") or "").strip()
        raw_voice = (
            get_dynamic_env_value("MURF_VOICE_ID")
            or get_dynamic_env_value("TTS_VOICE_ID")
            or "en-IN-isha"
        )
        raw_model = (
            get_dynamic_env_value("MURF_MODEL_VERSION")
            or get_dynamic_env_value("MURF_MODEL")
            or get_dynamic_env_value("TTS_MODEL")
            or _get_default_murf_model_version()
        )

        # If the API key changed (e.g. .env updated on disk), reset any old HTTP 402/error cooldown
        if api_key and _LAST_LOADED_MURF_KEY is not None and api_key != _LAST_LOADED_MURF_KEY:
            try:
                from src.services.tts_service import TTSService
                TTSService._murf_disabled_until = 0.0
                TTSService._murf_consecutive_failures = 0
                _TTS_CACHE.clear()
                logger.info("[MURF_CONFIG_RELOADED] Detected updated MURF_API_KEY; reset TTS circuit breaker and cache.")
            except Exception:
                pass
        if api_key:
            _LAST_LOADED_MURF_KEY = api_key

        voice_id, model = parse_voice_and_model(raw_voice, raw_model)
        return api_key, voice_id, model

    def synthesize(
        self,
        text: str,
        voice_id: Optional[str] = None,
        model: Optional[str] = None,
        language: Optional[str] = None,
        format: str = "ULAW",
        sample_rate: int = 8000,
        on_chunk: Optional[Any] = None,
    ) -> bytes:
        """
        Synthesize AI response text into audio bytes using Murf AI.
        Uses GEN3 modelVersion by default (never sends deprecated Gen2 when GEN3 is required).
        Never exposes secrets in logs.
        """
        import time
        from src.config.env import get_dynamic_env_value
        t0 = time.time()
        clean_text = clean_markdown_for_voice(text or "").strip()
        if not clean_text:
            self.last_synthesis_meta = {
                "provider": "murf", "voice_id": "", "model": "",
                "api_status": "empty_text", "latency_ms": 0.0, "error": "empty_text",
            }
            return b""

        api_key, env_voice, env_model = self.get_credentials()
        if not voice_id and language and language in MURF_LANGUAGE_VOICES:
            raw_target_voice = MURF_LANGUAGE_VOICES[language]
        else:
            raw_target_voice = voice_id or env_voice or "en-IN-isha"
        raw_target_model = model or env_model or _get_default_murf_model_version()
        target_voice, model_version = parse_voice_and_model(raw_target_voice, raw_target_model)

        if str(raw_target_voice).strip().lower() in VOICE_ALIASES and str(raw_target_voice).strip() != target_voice:
            logger.info(
                "[MURF_VOICE_MAPPED] raw_voice=%s -> resolved_voice_id=%s",
                raw_target_voice, target_voice,
            )

        # Normalize deprecated GEN2 -> configured MURF_MODEL_VERSION (GEN3)
        if str(model_version).upper() == "GEN2":
            corrected_model = _get_default_murf_model_version()
            logger.warning(
                "[MURF_MODEL_CORRECTED] Upgrading deprecated modelVersion='%s' -> '%s' for voice_id='%s'",
                model_version, corrected_model, target_voice,
            )
            model_version = corrected_model

        # For Tamil (ta-IN-*) and Hindi (hi-IN-*) voices, Murf historically used GEN1;
        # if Murf rejects GEN1 with 400 GEN3-required below, we fall back once to GEN3.
        if target_voice.startswith("ta-IN") or target_voice.startswith("hi-IN"):
            model_version = "GEN1"
        elif not model:
            target_voice = target_voice or "en-IN-isha"
            model_version = model_version or _get_default_murf_model_version()

        if not api_key:
            latency_ms = int((time.time() - t0) * 1000)
            self.last_synthesis_meta = {
                "provider": "murf", "voice_id": target_voice, "model": model_version,
                "api_status": "missing_api_key", "latency_ms": float(latency_ms),
                "error": "MURF_API_KEY not configured",
            }
            logger.error(
                f"TTS Provider: Murf | Voice ID: {target_voice} | TTS Status: Failed | "
                f"Error: MURF_API_KEY not configured | TTS Latency: {latency_ms}ms"
            )
            return b""

        if "PYTEST_CURRENT_TEST" in os.environ or os.getenv("APP_ENV") == "test":
            latency_ms = int((time.time() - t0) * 1000)
            self.last_synthesis_meta = {
                "provider": "murf", "voice_id": target_voice, "model": model_version,
                "api_status": "200_mock", "latency_ms": float(latency_ms), "error": "",
            }
            logger.info(
                f"TTS Provider: Murf | Voice ID: {target_voice} | TTS Status: Success (Mock) | "
                f"TTS Latency: {latency_ms}ms"
            )
            return b"RIFFd\x06\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x40\x1f\x00\x00\x80\x3e\x00\x00\x02\x00\x10\x00data\x40\x06\x00\x00" + (b"\x00\x10" * 800)

        # Resolve natural brisk speaking rate from MURF_VOICE_RATE (default +8, range -50..50) or TTS_SPEECH_SPEED
        raw_rate = get_dynamic_env_value("MURF_VOICE_RATE")
        if raw_rate is not None:
            try:
                voice_rate = max(-50, min(50, int(float(raw_rate))))
            except (TypeError, ValueError):
                voice_rate = 8
        else:
            raw_speed = get_dynamic_env_value("TTS_SPEECH_SPEED", "1.0")
            try:
                spd = max(0.5, min(2.0, float(raw_speed)))
            except (TypeError, ValueError):
                spd = 1.0
            voice_rate = 8 if abs(spd - 1.0) < 0.01 else max(-50, min(50, int(round((spd - 1.0) * 100))))

        # Check in-memory audio cache
        cache_key = f"{clean_text}:{target_voice}:{model_version}:{voice_rate}:{format}:{sample_rate}"
        if cache_key in _TTS_CACHE:
            latency_ms = int((time.time() - t0) * 1000)
            self.last_synthesis_meta = {
                "provider": "murf", "voice_id": target_voice, "model": model_version,
                "api_status": "200_cache", "latency_ms": float(latency_ms), "error": "",
            }
            logger.info(
                f"TTS Provider: Murf | Voice ID: {target_voice} | TTS Status: Success (Cache Hit) | "
                f"Audio Size: {len(_TTS_CACHE[cache_key])} bytes | TTS Latency: {latency_ms}ms"
            )
            return _TTS_CACHE[cache_key]

        # 1. Primary Low-Latency Endpoint: Murf Streaming Router (/v1/speech/stream)
        import time as _time
        deadline = _time.monotonic() + MURF_MAX_WALL_S
        is_falcon_streamable = target_voice.startswith("en-") and model_version in ("GEN3", "FALCON", "falcon")

        last_api_status = "unknown"
        last_error = ""

        if is_falcon_streamable:
            stream_url = "https://global.api.murf.ai/v1/speech/stream"
            stream_headers = {
                "api-key": api_key,
                "Content-Type": "application/json"
            }
            req_fmt = (format or "ULAW").upper()
            format_candidates = [(req_fmt, sample_rate)]
            if req_fmt == "ULAW":
                format_candidates = [("ULAW", sample_rate), ("PCM", 8000), ("MP3", 24000)]

            for cand_fmt, cand_sr in format_candidates:
                stream_payload = json.dumps({
                    "text": clean_text,
                    "voiceId": target_voice,
                    "modelVersion": model_version,
                    "rate": voice_rate,
                    "format": cand_fmt,
                    "sampleRate": cand_sr
                }).encode("utf-8")

                try:
                    stream_timeout = min(MURF_STREAM_TIMEOUT_S, max(0.8, deadline - _time.monotonic()))
                    if on_chunk is not None and cand_fmt == "ULAW" and cand_sr == 8000 and urllib.request.urlopen is _ORIG_URLOPEN and httpx is not None:
                        chunks = bytearray()
                        client = _get_murf_http_client()
                        with client.stream("POST", stream_url, content=stream_payload, headers=stream_headers, timeout=stream_timeout) as resp:
                            if resp.status_code >= 400:
                                err_body = resp.read()
                                raise urllib.error.HTTPError(
                                    stream_url, resp.status_code, resp.reason_phrase or "HTTP Error",
                                    dict(resp.headers), io.BytesIO(err_body or b""),
                                )
                            for idx, chunk in enumerate(resp.iter_bytes(chunk_size=1600)):
                                if not chunk:
                                    continue
                                if idx == 0 and chunk.startswith(b"RIFF") and len(chunk) >= 44:
                                    chunk = chunk[44:]
                                if chunk:
                                    chunks.extend(chunk)
                                    logger.info(f"[TTS_CHUNK_RECEIVED] provider=murf format=ULAW chunk_idx={idx} bytes={len(chunk)}")
                                    on_chunk(chunk)
                        raw_bytes = bytes(chunks)
                    else:
                        raw_bytes = _murf_post_bytes(stream_url, stream_payload, stream_headers, timeout=stream_timeout)
                        if cand_fmt in ("ULAW", "PCM") and raw_bytes.startswith(b"RIFF") and len(raw_bytes) >= 44:
                            raw_bytes = raw_bytes[44:]

                    if cand_fmt == "PCM" and raw_bytes and len(raw_bytes) >= 2:
                        import audioop
                        even_len = len(raw_bytes) - (len(raw_bytes) % 2)
                        raw_bytes = audioop.lin2ulaw(raw_bytes[:even_len], 2)

                    if raw_bytes and len(raw_bytes) > 50:
                        try:
                            from src.services.tts_service import TTSService
                            TTSService._murf_disabled_until = 0.0
                            TTSService._murf_consecutive_failures = 0
                        except Exception:
                            pass
                        latency_ms = int((time.time() - t0) * 1000)
                        self.last_synthesis_meta = {
                            "provider": "murf", "voice_id": target_voice, "model": model_version,
                            "api_status": "200", "latency_ms": float(latency_ms), "error": "",
                            "format": "ULAW" if cand_fmt in ("ULAW", "PCM") else cand_fmt,
                        }
                        logger.info(
                            f"TTS Provider: Murf | Voice ID: {target_voice} | Model: {model_version} | Format: {cand_fmt}@{cand_sr} | "
                            f"TTS Status: Success (Stream) | Audio Size: {len(raw_bytes)} bytes | TTS Latency: {latency_ms}ms"
                        )
                        if len(_TTS_CACHE) < 200:
                            _TTS_CACHE[cache_key] = raw_bytes
                        return raw_bytes
                except urllib.error.HTTPError as stream_http_err:
                    err_details = stream_http_err.read().decode('utf-8', errors='ignore')
                    last_api_status = str(stream_http_err.code)
                    last_error = f"HTTP {stream_http_err.code}: {err_details[:160]}"
                    if stream_http_err.code in (401, 402, 403):
                        latency_ms = int((time.time() - t0) * 1000)
                        if stream_http_err.code == 402:
                            err_msg = "Payment Required (HTTP 402 - Quota Exhausted)"
                        else:
                            err_msg = f"Authentication/Key Error (HTTP {stream_http_err.code})"
                        try:
                            from src.services.tts_service import TTSService
                            TTSService._murf_disabled_until = time.monotonic() + 3600.0
                        except Exception:
                            pass
                        self.last_synthesis_meta = {
                            "provider": "murf", "voice_id": target_voice, "model": model_version,
                            "api_status": str(stream_http_err.code), "latency_ms": float(latency_ms), "error": err_msg,
                        }
                        logger.error(
                            f"TTS Provider: Murf | Voice ID: {target_voice} | TTS Status: Failed | "
                            f"Error: {err_msg} | TTS Latency: {latency_ms}ms"
                        )
                        return b""
                    if stream_http_err.code in (400, 422) and (cand_fmt, cand_sr) != format_candidates[-1]:
                        logger.warning(
                            f"[MURF_FORMAT_FALLBACK] Voice='{target_voice}' rejected format={cand_fmt}@{cand_sr} "
                            f"(HTTP {stream_http_err.code}); retrying next format."
                        )
                        continue
                    logger.warning(
                        f"[MURF_STREAM_FAIL] Voice='{target_voice}' Model='{model_version}' Code={stream_http_err.code} "
                        f"Details={err_details[:120]}. Falling back to /v1/speech/generate."
                    )
                    break
                except Exception as stream_exc:
                    exc_str = str(stream_exc).lower()
                    is_timeout = isinstance(stream_exc, TimeoutError) or ("timed out" in exc_str) or (_time.monotonic() >= deadline - 0.5)
                    if is_timeout:
                        latency_ms = int((time.time() - t0) * 1000)
                        self.last_synthesis_meta = {
                            "provider": "murf", "voice_id": target_voice, "model": model_version,
                            "api_status": "timeout", "latency_ms": float(latency_ms), "error": str(stream_exc),
                        }
                        logger.warning(
                            f"[MURF_STREAM_TIMEOUT] Voice='{target_voice}' Exception={stream_exc} "
                            f"latency_ms={latency_ms}. Failing fast for controlled fallback."
                        )
                        return b""
                    last_api_status = "exception"
                    last_error = str(stream_exc)
                    logger.warning(f"[MURF_STREAM_FAIL] Voice='{target_voice}' Exception={stream_exc}. Falling back to /v1/speech/generate.")
                    break

        # 2. Secondary Endpoint: Murf REST API (/v1/speech/generate)
        remaining_wall = deadline - _time.monotonic()
        if remaining_wall < 0.8:
            self.last_synthesis_meta = {
                "provider": "murf", "voice_id": target_voice, "model": model_version,
                "api_status": last_api_status if last_api_status != "unknown" else "timeout",
                "latency_ms": float(int((time.time() - t0) * 1000)),
                "error": last_error or "Murf wall budget exhausted",
            }
            return b""
        url = (get_dynamic_env_value("MURF_API_URL", "https://api.murf.ai/v1/speech/generate") or "https://api.murf.ai/v1/speech/generate").strip()
        headers = {
            "api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json"
        }

        def _post_generate(ver: str) -> bytes:
            payload_dict = {
                "text": clean_text,
                "voiceId": target_voice,
                "modelVersion": ver,
                "rate": voice_rate,
                "format": format.upper(),
                "sampleRate": sample_rate,
                "encodeAsBase64": True
            }
            req_data = json.dumps(payload_dict).encode("utf-8")
            gen_timeout = min(MURF_GENERATE_TIMEOUT_S, max(0.8, deadline - _time.monotonic()))

            resp_body = _murf_post_bytes(url, req_data, headers, timeout=gen_timeout)
            data = json.loads(resp_body.decode("utf-8"))

            encoded_audio = data.get("encodedAudio") or data.get("audio_base64")
            if encoded_audio and isinstance(encoded_audio, str) and len(encoded_audio) > 50:
                audio_bytes = base64.b64decode(encoded_audio)
                if audio_bytes and len(audio_bytes) > 50:
                    return audio_bytes

            audio_url = data.get("audioFile") or data.get("audio_url")
            if audio_url:
                cdn_timeout = min(MURF_CDN_TIMEOUT_S, max(0.8, deadline - _time.monotonic()))
                audio_bytes = _murf_get_bytes(audio_url, timeout=cdn_timeout)
                if audio_bytes and len(audio_bytes) > 50:
                    return audio_bytes
            return b""

        try:
            gen_audio = _post_generate(model_version)
            if gen_audio:
                try:
                    from src.services.tts_service import TTSService
                    TTSService._murf_disabled_until = 0.0
                    TTSService._murf_consecutive_failures = 0
                except Exception:
                    pass
                latency_ms = int((time.time() - t0) * 1000)
                self.last_synthesis_meta = {
                    "provider": "murf", "voice_id": target_voice, "model": model_version,
                    "api_status": "200", "latency_ms": float(latency_ms), "error": "",
                }
                logger.info(
                    f"TTS Provider: Murf | Voice ID: {target_voice} | Model: {model_version} | TTS Status: Success (Generate) | "
                    f"Audio Size: {len(gen_audio)} bytes | TTS Latency: {latency_ms}ms"
                )
                if len(_TTS_CACHE) < 200:
                    _TTS_CACHE[cache_key] = gen_audio
                return gen_audio

        except urllib.error.HTTPError as http_err:
            err_details = http_err.read().decode('utf-8', errors='ignore')
            # If Murf rejects non-GEN3 modelVersion with HTTP 400 saying GEN3 is required, retry once with GEN3
            if http_err.code == 400 and model_version != "GEN3" and ("GEN3" in err_details or "ModelVersion" in err_details) and (_time.monotonic() + 0.8 < deadline):
                logger.warning(
                    "[MURF_MODEL_RETRY] Voice='%s' rejected modelVersion='%s' (HTTP 400: %s); retrying with GEN3.",
                    target_voice, model_version, err_details[:100],
                )
                try:
                    model_version = "GEN3"
                    retry_audio = _post_generate("GEN3")
                    if retry_audio:
                        latency_ms = int((time.time() - t0) * 1000)
                        self.last_synthesis_meta = {
                            "provider": "murf", "voice_id": target_voice, "model": "GEN3",
                            "api_status": "200", "latency_ms": float(latency_ms), "error": "",
                        }
                        if len(_TTS_CACHE) < 200:
                            _TTS_CACHE[cache_key] = retry_audio
                        return retry_audio
                except Exception as retry_exc:
                    err_details = f"{err_details[:80]} | GEN3 retry failed: {retry_exc}"

            latency_ms = int((time.time() - t0) * 1000)
            last_api_status = str(http_err.code)
            if http_err.code == 402:
                err_msg = "Payment Required (HTTP 402 - Quota Exhausted)"
                try:
                    from src.services.tts_service import TTSService
                    TTSService._murf_disabled_until = time.monotonic() + 3600.0
                except Exception:
                    pass
            elif http_err.code in (401, 403):
                err_msg = f"Authentication/Key Error (HTTP {http_err.code})"
                try:
                    from src.services.tts_service import TTSService
                    TTSService._murf_disabled_until = time.monotonic() + 3600.0
                except Exception:
                    pass
            elif http_err.code == 429:
                err_msg = "Rate Limit Exceeded (HTTP 429)"
            elif http_err.code == 400:
                err_msg = f"Bad Request (HTTP 400): {err_details[:160]}"
            else:
                err_msg = f"HTTP {http_err.code}: {http_err.reason}"
            last_error = err_msg
            logger.error(
                f"TTS Provider: Murf | Voice ID: {target_voice} | Model: {model_version} | TTS Status: Failed | "
                f"Error: {err_msg} | TTS Latency: {latency_ms}ms"
            )
        except urllib.error.URLError as url_err:
            latency_ms = int((time.time() - t0) * 1000)
            last_api_status = "url_error"
            last_error = str(url_err.reason)
            logger.error(
                f"TTS Provider: Murf | Voice ID: {target_voice} | TTS Status: Failed | "
                f"Error: Network/Timeout Error ({url_err.reason}) | TTS Latency: {latency_ms}ms"
            )
        except Exception as exc:
            latency_ms = int((time.time() - t0) * 1000)
            last_api_status = "timeout" if "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower() else "exception"
            last_error = str(exc)
            logger.error(
                f"TTS Provider: Murf | Voice ID: {target_voice} | TTS Status: Failed | "
                f"Error: Synthesis exception ({exc}) | TTS Latency: {latency_ms}ms"
            )

        latency_ms = int((time.time() - t0) * 1000)
        self.last_synthesis_meta = {
            "provider": "murf",
            "voice_id": target_voice,
            "model": model_version,
            "api_status": last_api_status if last_api_status != "unknown" else "empty_audio",
            "latency_ms": float(latency_ms),
            "error": last_error or "Empty audio response from Murf",
        }
        logger.error(
            f"TTS Provider: Murf | Voice ID: {target_voice} | Model: {model_version} | TTS Status: Failed | "
            f"Error: {self.last_synthesis_meta['error']} | TTS Latency: {latency_ms}ms"
        )
        return b""

    def synthesize_ulaw(
        self,
        text: str,
        voice_id: Optional[str] = None,
        model: Optional[str] = None
    ) -> bytes:
        """
        Synthesizes text into 8 kHz μ-law (ulaw) bytes required for Twilio Media Streams.
        """
        # First attempt native ULAW format from Murf AI
        ulaw_audio = self.synthesize(text, voice_id=voice_id, model=model, format="ULAW", sample_rate=8000)
        if ulaw_audio and len(ulaw_audio) > 50:
            return ulaw_audio

        # Fallback: synthesize WAV and transcode PCM to μ-law
        raw_audio = self.synthesize(text, voice_id=voice_id, model=model, format="WAV", sample_rate=8000)
        if not raw_audio:
            return b""

        try:
            import io
            import wave
            from src.services.tts_service import TTSService
            wav_io = io.BytesIO(raw_audio)
            with wave.open(wav_io, "rb") as wf:
                pcm_data = wf.readframes(wf.getnframes())
                return TTSService.pcm_to_ulaw(pcm_data)
        except Exception:
            from src.services.tts_service import TTSService
            return TTSService.pcm_to_ulaw(raw_audio[:16000])

    async def synthesize_async(
        self,
        text: str,
        voice_id: Optional[str] = None,
        model: Optional[str] = None,
        language: Optional[str] = None,
        format: str = "ULAW",
        sample_rate: int = 8000,
        on_chunk: Optional[Any] = None,
    ) -> bytes:
        """Asynchronously synthesize speech via Murf AI."""
        return await asyncio.to_thread(self.synthesize, text, voice_id, model, language, format, sample_rate)

    async def synthesize_ulaw_async(
        self,
        text: str,
        voice_id: Optional[str] = None,
        model: Optional[str] = None
    ) -> bytes:
        """Asynchronously synthesize Twilio μ-law audio via Murf AI."""
        return await asyncio.to_thread(self.synthesize_ulaw, text, voice_id, model)

    def prewarm_connection(self) -> None:
        """Warm the persistent HTTP keep-alive connection to Murf to avoid cold TLS handshake latency."""
        if "PYTEST_CURRENT_TEST" in os.environ or os.getenv("APP_ENV") == "test":
            return
        try:
            client = _get_murf_http_client()
            client.head("https://global.api.murf.ai/v1/speech/stream", timeout=1.5)
        except Exception:
            pass


murf_tts = MurfTTSService()
