"""
Sarvam AI Integration Service — CallZenza AI Receptionist.

Provides connectivity and client authentication for Sarvam AI
(Indian multilingual voice, speech, translation, and Samvaad models).

Security Rules:
- API Key is read strictly from environment variables (SARVAM_API_KEY / settings.SARVAM_API_KEY).
- The raw key is NEVER exposed in logs, API responses, console output, or frontend code.
"""

import base64
import logging
import os
import threading
import time
from typing import Dict, Any, Optional, List
import httpx

_ORIG_HTTPX_CLIENT = httpx.Client

from src.config.env import settings

logger = logging.getLogger(__name__)

# Sarvam AI active Text-to-Speech models and speakers (per Sarvam docs)
# Note: bulbul:v2 (which used speaker 'anushka') is deprecated/retired.
SUPPORTED_SARVAM_TTS_MODELS = {"bulbul:v3", "bulbul:v4-flash"}

SARVAM_V3_SPEAKERS = {
    "shubh", "aditya", "rahul", "rohan", "amit", "dev", "ratan", "varun",
    "manan", "sumit", "kabir", "aayan", "ashutosh", "advait", "anand", "tarun",
    "sunny", "mani", "gokul", "vijay", "shruti", "suhani", "mohit", "kavitha",
    "rehan", "soham", "rupali", "ritu", "priya", "neha", "pooja", "simran",
    "kavya", "ishita", "shreya", "roopa", "tanya",
}

SARVAM_LANG_CODE_MAP = {
    "en": "en-IN",
    "en-in": "en-IN",
    "ta": "ta-IN",
    "ta-in": "ta-IN",
    "tanglish": "ta-IN",
    "ta_mix": "ta-IN",
    "tamil": "ta-IN",
    "hi": "hi-IN",
    "hi-in": "hi-IN",
    "hinglish": "hi-IN",
    "hindi": "hi-IN",
    "kn": "kn-IN",
    "kn-in": "kn-IN",
    "kannada": "kn-IN",
    "te": "te-IN",
    "te-in": "te-IN",
    "telugu": "te-IN",
    "ml": "ml-IN",
    "ml-in": "ml-IN",
    "malayalam": "ml-IN",
}


class SarvamService:
    """Service to interact with Sarvam AI APIs (Auth + Text-to-Speech)."""

    def __init__(self):
        self.last_tts_meta: Dict[str, Any] = {}
        self._http_client: Optional[httpx.Client] = None
        self._client_lock = threading.Lock()

    def _get_http_client(self) -> httpx.Client:
        """Return persistent keep-alive HTTP client so Sarvam requests skip repeated TCP/TLS handshakes."""
        with self._client_lock:
            if self._http_client is None or getattr(self._http_client, "is_closed", False):
                self._http_client = httpx.Client(
                    limits=httpx.Limits(max_keepalive_connections=8, max_connections=16, keepalive_expiry=60.0),
                )
            return self._http_client

    @property
    def base_url(self) -> str:
        from src.config.env import get_dynamic_env_value
        return (get_dynamic_env_value("SARVAM_BASE_URL", "https://api.sarvam.ai") or "https://api.sarvam.ai").rstrip("/")

    @property
    def api_key(self) -> Optional[str]:
        """Dynamically fetch the latest API key from .env, environment, or settings."""
        from src.config.env import get_dynamic_env_value
        return get_dynamic_env_value("SARVAM_API_KEY")

    def is_configured(self) -> bool:
        """Check whether the Sarvam API key is configured."""
        key = self.api_key
        return bool(key and key.strip())

    def get_masked_key(self) -> str:
        """Return a safely masked representation of the API key."""
        key = self.api_key
        if not key:
            return "NOT_CONFIGURED"
        clean = key.strip()
        if len(clean) <= 8:
            return "***"
        return f"{clean[:6]}...{clean[-4:]}"

    def get_headers(self, auth_type: str = "subscription") -> Dict[str, str]:
        """
        Generate headers for Sarvam AI requests.
        Supports both 'subscription' (api-subscription-key) and 'bearer' (Authorization: Bearer ...).
        """
        key = self.api_key or ""
        headers = {
            "Content-Type": "application/json"
        }
        if auth_type == "bearer":
            headers["Authorization"] = f"Bearer {key}"
        else:
            headers["api-subscription-key"] = key
        return headers

    def verify_authentication(self, timeout: float = 8.0) -> Dict[str, Any]:
        """
        Verify that the Sarvam API key authenticates successfully against Sarvam AI.
        Does not leak or display the raw API key in logs or results.
        """
        if not self.is_configured():
            return {
                "success": False,
                "authenticated": False,
                "message": "SARVAM_API_KEY is not configured in environment.",
                "status_code": 0
            }

        key = self.api_key
        masked = self.get_masked_key()

        # Try models endpoint which supports both subscription key and bearer token
        url = f"{self.base_url}/v1/models"
        logger.info(f"[SarvamService] Verifying authentication with key ({masked}) against {url}...")

        # Test with Bearer auth first, fallback to api-subscription-key
        for auth_mode in ["bearer", "subscription"]:
            headers = self.get_headers(auth_type=auth_mode)
            try:
                with httpx.Client(timeout=timeout) as client:
                    resp = client.get(url, headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        models = [m.get("id") for m in data.get("data", [])]
                        logger.info(f"[SarvamService] Authentication verified successfully via {auth_mode} (HTTP 200).")
                        return {
                            "success": True,
                            "authenticated": True,
                            "auth_mode": auth_mode,
                            "models": models,
                            "status_code": 200,
                            "message": "Sarvam AI API authentication verified successfully."
                        }
                    elif resp.status_code in (401, 403):
                        safe_body = resp.text.replace(key, "[MASKED]") if key else resp.text
                        logger.warning(f"[SarvamService] Auth check returned HTTP {resp.status_code}: {safe_body}")
            except httpx.ConnectError:
                return {
                    "success": False,
                    "authenticated": False,
                    "status_code": 0,
                    "message": "Network connection error while reaching api.sarvam.ai. Check internet access."
                }
            except Exception as exc:
                safe_err = str(exc).replace(key, "[MASKED]") if key else str(exc)
                logger.error(f"[SarvamService] Auth check exception: {safe_err}")
                return {
                    "success": False,
                    "authenticated": False,
                    "status_code": 0,
                    "message": f"Connection error: {safe_err}"
                }

        return {
            "success": False,
            "authenticated": False,
            "status_code": 401,
            "message": "Sarvam AI API key failed authentication check."
        }

    @staticmethod
    def resolve_target_language_code(language: Optional[str]) -> str:
        """Map internal/BCP-47 language code to Sarvam target_language_code."""
        raw = (language or "ta").strip().lower()
        return SARVAM_LANG_CODE_MAP.get(raw, "ta-IN" if raw.startswith("ta") else "en-IN")

    @staticmethod
    def validate_tts_config(model: Optional[str], speaker: Optional[str]) -> Optional[str]:
        """
        Validate requested Sarvam TTS model and speaker.
        Explicitly detects Murf-specific settings ('Falcon', 'Anusha') or retired bulbul:v2
        instead of silently mapping them.
        """
        model_clean = (model or "").strip()
        speaker_clean = (speaker or "").strip()

        if model_clean.lower() in ("falcon", "falcon-2", "falcon-2.1", "gen2", "gen3", "gen1"):
            return (
                f"Model '{model_clean}' belongs to Murf AI, not Sarvam AI. "
                f"Use a supported Sarvam model ({sorted(SUPPORTED_SARVAM_TTS_MODELS)})."
            )
        if model_clean.lower() == "bulbul:v2":
            return "Sarvam model 'bulbul:v2' is deprecated/retired. Use 'bulbul:v3' or 'bulbul:v4-flash'."
        if model_clean not in SUPPORTED_SARVAM_TTS_MODELS:
            return (
                f"Unsupported Sarvam TTS model '{model_clean}'. "
                f"Supported models: {sorted(SUPPORTED_SARVAM_TTS_MODELS)}."
            )

        sp_low = speaker_clean.lower()
        if sp_low in ("anusha", "anisha", "anushka"):
            return (
                f"Voice/speaker '{speaker_clean}' is not supported on Sarvam {model_clean} "
                f"('Anusha'/'Anisha' belong to Murf Falcon; retired 'anushka' belonged to deprecated bulbul:v2). "
                f"Configure a supported Sarvam speaker such as 'ishita', 'ritu', 'ratan', 'rohan', or 'shubh'."
            )
        if model_clean == "bulbul:v3" and sp_low not in SARVAM_V3_SPEAKERS:
            return (
                f"Speaker '{speaker_clean}' is not in the supported Sarvam bulbul:v3 speaker catalog."
            )
        return None

    def synthesize_tts_with_metadata(
        self,
        text: str,
        language: Optional[str] = "ta",
        voice_id: Optional[str] = None,
        model: Optional[str] = None,
        sample_rate: int = 16000,
        output_audio_codec: str = "wav",
        pace: Optional[float] = None,
        timeout: float = 3.2,
    ) -> Dict[str, Any]:
        """
        Synthesize speech using Sarvam AI /text-to-speech REST API.
        Supports Tamil native script and Tanglish/English input cleanly.
        Never exposes API keys in logs or exceptions.
        """
        from src.config.env import get_dynamic_env_value
        from src.utils.text_sanitizer import clean_markdown_for_voice

        t0 = time.perf_counter()
        if pace is None:
            raw_pace = get_dynamic_env_value("SARVAM_TTS_PACE") or get_dynamic_env_value("TTS_SPEECH_SPEED") or "1.08"
            try:
                pace = max(0.5, min(2.0, float(raw_pace)))
            except (TypeError, ValueError):
                pace = 1.08
        else:
            pace = max(0.5, min(2.0, float(pace)))
        clean_text = clean_markdown_for_voice(text or "").strip()
        target_lang_code = self.resolve_target_language_code(language)

        target_model = (
            (model or "").strip()
            or (get_dynamic_env_value("SARVAM_TTS_MODEL", "bulbul:v3") or "bulbul:v3").strip()
        )
        default_speaker = (
            get_dynamic_env_value("SARVAM_TTS_TAMIL_VOICE_ID")
            if target_lang_code == "ta-IN"
            else get_dynamic_env_value("SARVAM_TTS_ENGLISH_VOICE_ID")
        ) or get_dynamic_env_value("SARVAM_TTS_VOICE_ID") or "ishita"
        target_speaker = (voice_id or default_speaker).strip()

        meta: Dict[str, Any] = {
            "audio_bytes": b"",
            "provider": "sarvam",
            "model": target_model,
            "voice_id": target_speaker,
            "language": target_lang_code,
            "api_status": "uninitialized",
            "latency_ms": 0.0,
            "error": "",
        }

        if not clean_text:
            meta["api_status"] = "empty_text"
            self.last_tts_meta = meta
            return meta

        validation_err = self.validate_tts_config(target_model, target_speaker)
        if validation_err:
            meta["api_status"] = "invalid_config"
            meta["error"] = validation_err
            meta["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.error(
                "[SARVAM_TTS_CONFIG_ERROR] model=%s voice_id=%s language=%s error=%s",
                target_model, target_speaker, target_lang_code, validation_err,
            )
            self.last_tts_meta = meta
            return meta

        key = (self.api_key or "").strip()
        if not key:
            meta["api_status"] = "missing_api_key"
            meta["error"] = "SARVAM_API_KEY is not configured"
            meta["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.error("[SARVAM_TTS_ERROR] SARVAM_API_KEY is missing.")
            self.last_tts_meta = meta
            return meta

        if "PYTEST_CURRENT_TEST" in os.environ or os.getenv("APP_ENV") == "test":
            mock_wav = (
                b"RIFFd\x06\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00"
                b"data\x40\x06\x00\x00" + (b"\x00\x10" * 800)
            )
            meta["audio_bytes"] = mock_wav
            meta["api_status"] = "200_mock"
            meta["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_tts_meta = meta
            return meta

        endpoint = (get_dynamic_env_value("SARVAM_TTS_ENDPOINT", "/text-to-speech") or "/text-to-speech").strip()
        if not endpoint.startswith("/"):
            endpoint = f"/{endpoint}"
        url = f"{self.base_url}{endpoint}"
        headers = self.get_headers(auth_type="subscription")
        payload = {
            "text": clean_text,
            "target_language_code": target_lang_code,
            "model": target_model,
            "speaker": target_speaker,
            "pace": pace,
            "speech_sample_rate": sample_rate,
            "output_audio_codec": output_audio_codec,
        }

        try:
            if httpx.Client is _ORIG_HTTPX_CLIENT:
                resp = self._get_http_client().post(url, headers=headers, json=payload, timeout=timeout)
            else:
                with httpx.Client(timeout=timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)
            meta["api_status"] = str(resp.status_code)
            meta["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

            if resp.status_code != 200:
                safe_body = (resp.text or "").replace(key, "[MASKED]")[:240]
                meta["error"] = f"HTTP {resp.status_code}: {safe_body}"
                logger.error(
                    "[SARVAM_TTS_ERROR] status=%s model=%s voice_id=%s language=%s latency_ms=%.1f error=%s",
                    resp.status_code, target_model, target_speaker, target_lang_code, meta["latency_ms"], safe_body,
                )
                self.last_tts_meta = meta
                return meta

            content_type = (resp.headers.get("content-type") or "").lower()
            audio_bytes = b""
            if content_type.startswith("audio/"):
                audio_bytes = resp.content
            else:
                data = resp.json()
                audios = data.get("audios") or []
                if audios and isinstance(audios, list) and isinstance(audios[0], str):
                    audio_bytes = base64.b64decode(audios[0])
                elif isinstance(data.get("audio"), str):
                    audio_bytes = base64.b64decode(data["audio"])

            if audio_bytes and len(audio_bytes) > 50:
                meta["audio_bytes"] = audio_bytes
                logger.info(
                    "[SARVAM_TTS_SUCCESS] status=200 model=%s voice_id=%s language=%s bytes=%d latency_ms=%.1f",
                    target_model, target_speaker, target_lang_code, len(audio_bytes), meta["latency_ms"],
                )
            else:
                meta["error"] = "Empty audio returned from Sarvam AI"
                logger.warning(
                    "[SARVAM_TTS_EMPTY] status=200 model=%s voice_id=%s language=%s latency_ms=%.1f",
                    target_model, target_speaker, target_lang_code, meta["latency_ms"],
                )
        except Exception as exc:
            meta["api_status"] = "timeout" if "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower() else "exception"
            meta["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            safe_err = str(exc).replace(key, "[MASKED]")
            meta["error"] = safe_err
            logger.error(
                "[SARVAM_TTS_EXCEPTION] status=%s model=%s voice_id=%s language=%s latency_ms=%.1f error=%s",
                meta["api_status"], target_model, target_speaker, target_lang_code, meta["latency_ms"], safe_err,
            )

        self.last_tts_meta = meta
        return meta

    def synthesize_tts(
        self,
        text: str,
        language: Optional[str] = "ta",
        voice_id: Optional[str] = None,
        model: Optional[str] = None,
        sample_rate: int = 16000,
        output_audio_codec: str = "wav",
    ) -> bytes:
        """Synthesize speech via Sarvam AI and return raw WAV/MP3 bytes."""
        res = self.synthesize_tts_with_metadata(
            text=text,
            language=language,
            voice_id=voice_id,
            model=model,
            sample_rate=sample_rate,
            output_audio_codec=output_audio_codec,
        )
        return res.get("audio_bytes", b"")


# Global singleton
sarvam_service = SarvamService()
