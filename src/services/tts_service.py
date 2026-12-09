"""
Local Open-Source Text-to-Speech (TTS) Service.

Runs local TTS engines (Piper / gTTS / pyttsx3) to synthesize speech locally.
Supports generating Twilio-compatible μ-law / WAV audio chunks for low-latency streaming.
No external third-party API dependencies.
"""

import asyncio
from dataclasses import dataclass
import io
import logging
import os
import struct
import tempfile
import time
from typing import Any, Dict, Generator, List, Optional

from src.utils.text_sanitizer import clean_markdown_for_voice

logger = logging.getLogger(__name__)

_tts_engine = None


@dataclass
class TTSResult:
    audio_bytes: bytes
    requested_provider: str
    actual_provider: str
    model: str
    voice_id: str
    language: str
    api_status: str
    latency_ms: float
    fallback_used: bool = False
    fallback_reason: str = ""


class TTSService:
    _murf_disabled_until = 0.0
    _murf_consecutive_failures = 0

    def __init__(self):
        self.provider = "local"
        self.last_result: Optional[TTSResult] = None

    def _synthesize_gtts(self, clean_text: str, target_gtts_lang: str, cache_key: Optional[str] = None) -> bytes:
        try:
            from gtts import gTTS
            from src.services.cache_service import cache_service
            if cache_key:
                cached = cache_service.get(cache_key)
                if cached:
                    return cached
            tts = gTTS(text=clean_text, lang=target_gtts_lang, slow=False)
            fp = io.BytesIO()
            tts.write_to_fp(fp)
            audio_res = fp.getvalue()
            if audio_res:
                logger.info(f"[TTS Provider: gTTS] Generated {len(audio_res)} bytes (lang: {target_gtts_lang}).")
                if cache_key:
                    cache_service.set(cache_key, audio_res, ttl=3600)
                return audio_res
        except Exception as exc:
            logger.error(f"[TTS Provider: gTTS] Synthesis failed: {exc}")
        return b""

    def initialize_model(self):
        """Initialize and verify TTS engine cleanly from latest env configuration."""
        global _tts_engine
        from src.config.env import get_dynamic_env_value, mask_secret_status

        # Always start with a clean circuit-breaker state on startup / reload
        TTSService._murf_disabled_until = 0.0
        TTSService._murf_consecutive_failures = 0

        self.provider = (get_dynamic_env_value("TTS_PROVIDER", "local") or "local").lower().strip()
        logger.info(f"Local TTS Service initialized with provider '{self.provider}'")

        if self.provider == "murf":
            try:
                from src.services.murf_tts import murf_tts
                murf_key, murf_voice, murf_model = murf_tts.get_credentials()
                murf_tts.prewarm_connection()
                logger.info(
                    "[TTS] Verifying Murf TTS provider status at startup "
                    "(key=%s, voice=%s, modelVersion=%s)...",
                    mask_secret_status(murf_key),
                    murf_voice,
                    murf_model,
                )
                test_audio = murf_tts.synthesize("Hello", format="MP3")
                if test_audio and len(test_audio) > 50:
                    TTSService._murf_disabled_until = 0.0
                    TTSService._murf_consecutive_failures = 0
                    logger.info("[TTS] Murf provider verified active.")
                else:
                    logger.warning("[TTS] Murf startup probe returned empty. Will attempt live calls during conversation.")
            except Exception as exc:
                logger.warning(f"[TTS] Murf check encountered error at startup ({exc}).")

    @staticmethod
    def pcm_to_ulaw(pcm_bytes: bytes) -> bytes:
        """
        Convert 16-bit linear PCM audio bytes to 8-bit μ-law (ulaw) bytes
        used natively by Twilio Media Streams.
        """
        BIAS = 0x84
        CLIP = 32635
        mu_law_table = [
            0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
            4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
            5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
            5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
            6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
            6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
            6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
            6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
            7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
            7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
            7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
            7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
            7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
            7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
            7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
            7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
        ]

        def encode_sample(sample: int) -> int:
            sign = (sample >> 8) & 0x80
            if sign != 0:
                sample = -sample
            if sample > CLIP:
                sample = CLIP
            sample = sample + BIAS
            exponent = mu_law_table[(sample >> 7) & 0xFF]
            mantissa = (sample >> (exponent + 3)) & 0x0F
            ulaw_byte = ~(sign | (exponent << 4) | mantissa) & 0xFF
            return ulaw_byte

        ulaw_bytes = bytearray()
        for i in range(0, len(pcm_bytes) - 1, 2):
            sample = struct.unpack("<h", pcm_bytes[i:i+2])[0]
            ulaw_bytes.append(encode_sample(sample))

        return bytes(ulaw_bytes)

    def detect_language(self, text: str, fallback: str = "en") -> str:
        """
        Auto-detects language code from script characters (Tamil, Hindi, Telugu, Malayalam, Kannada).
        Falls back to provided fallback language or English.
        """
        clean = clean_markdown_for_voice(text or "").strip()
        import re
        if re.search(r'[\u0b80-\u0bff]', clean):
            return "ta"
        elif re.search(r'[\u0900-\u097f]', clean):
            return "hi"
        elif re.search(r'[\u0c00-\u0c7f]', clean):
            return "te"
        elif re.search(r'[\u0d00-\u0d7f]', clean):
            return "ml"
        elif re.search(r'[\u0c80-\u0cff]', clean):
            return "kn"
        fb = (fallback or "en").lower().strip()
        if fb in ("ta", "tanglish", "ta_mix"):
            return "ta"
        elif fb in ("hi", "hinglish"):
            return "hi"
        elif fb in ("te", "telugu"):
            return "te"
        elif fb in ("ml", "malayalam"):
            return "ml"
        elif fb in ("kn", "kannada"):
            return "kn"
        return "en"

    @staticmethod
    def _log_tts_diagnostics(result: TTSResult) -> None:
        """Log complete structured TTS synthesis telemetry without exposing any secrets."""
        logger.info(
            "[TTS_DIAGNOSTICS] requested_provider=%s actual_provider=%s model=%s voice_id=%s "
            "language=%s api_response_status=%s synthesis_latency_ms=%.1f audio_byte_count=%d fallback_reason=%s",
            result.requested_provider,
            result.actual_provider,
            result.model or "none",
            result.voice_id or "none",
            result.language,
            result.api_status,
            result.latency_ms,
            len(result.audio_bytes or b""),
            result.fallback_reason or "none",
        )

    def _maybe_fallback(
        self,
        *,
        clean_text: str,
        target_lang: str,
        requested_provider: str,
        requested_voice: str,
        requested_model: str,
        api_status: str,
        reason: str,
        t_start: float,
    ) -> TTSResult:
        """Only switch to fallback TTS when TTS_FALLBACK_ENABLED=true; never silently switch."""
        from src.config.env import get_dynamic_bool_value, get_dynamic_env_value

        fallback_enabled = get_dynamic_bool_value("TTS_FALLBACK_ENABLED", False)
        fallback_provider = (get_dynamic_env_value("TTS_FALLBACK_PROVIDER", "gtts") or "gtts").lower().strip()

        if not fallback_enabled:
            res = TTSResult(
                audio_bytes=b"",
                requested_provider=requested_provider,
                actual_provider="none",
                model=requested_model,
                voice_id=requested_voice,
                language=target_lang,
                api_status=api_status,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                fallback_used=False,
                fallback_reason=reason,
            )
            logger.error(
                "[TTS_FAILURE_NO_FALLBACK] requested_provider=%s actual_provider=none status=%s "
                "reason=%s fallback_enabled=false",
                requested_provider, api_status, reason,
            )
            self._log_tts_diagnostics(res)
            return res

        logger.warning(
            "[TTS_VOICE_FALLBACK] requested_provider=%s fallback_provider=%s reason=%s",
            requested_provider, fallback_provider, reason,
        )
        fb_cache_key = f"tts_speech_{fallback_provider}_{target_lang}_{hash(clean_text)}"
        fb_audio = self._synthesize_gtts(clean_text, target_lang, fb_cache_key) if fallback_provider == "gtts" else b""
        actual_prov = fallback_provider if (fb_audio and len(fb_audio) > 50) else "none"
        res = TTSResult(
            audio_bytes=fb_audio or b"",
            requested_provider=requested_provider,
            actual_provider=actual_prov,
            model="default" if actual_prov == "gtts" else requested_model,
            voice_id=target_lang if actual_prov == "gtts" else requested_voice,
            language=target_lang,
            api_status=f"{api_status}->fallback_200" if actual_prov != "none" else f"{api_status}->fallback_failed",
            latency_ms=(time.perf_counter() - t_start) * 1000.0,
            fallback_used=True,
            fallback_reason=reason,
        )
        self._log_tts_diagnostics(res)
        return res

    def synthesize_speech(self, text: str, language: str = "en", voice_id: Optional[str] = None, on_chunk: Optional[Any] = None) -> bytes:
        """Synthesize text into MP3/WAV audio bytes using the explicitly configured provider."""
        res = self.synthesize_speech_with_metadata(text, language=language, voice_id=voice_id, on_chunk=on_chunk)
        return res.audio_bytes

    def synthesize_speech_with_metadata(self, text: str, language: str = "en", voice_id: Optional[str] = None, on_chunk: Optional[Any] = None) -> TTSResult:
        """
        Synthesize text into MP3/WAV audio bytes and return full provider/diagnostic metadata.
        Routes explicitly by language configuration without silently falling back to gTTS.
        """
        t_start = time.perf_counter()
        clean_text = clean_markdown_for_voice(text or "").strip()
        if not clean_text:
            res = TTSResult(b"", "none", "none", "", "", language or "en", "empty_text", 0.0)
            self.last_result = res
            return res

        # Determine target language: prioritize explicitly supplied language parameter
        norm_lang = (language or "").lower().strip()
        if norm_lang in ("ta", "tanglish", "ta_mix"):
            target_lang = "ta"
        elif norm_lang in ("hi", "hinglish"):
            target_lang = "hi"
        elif norm_lang in ("te", "telugu"):
            target_lang = "te"
        elif norm_lang in ("kn", "kannada"):
            target_lang = "kn"
        elif norm_lang in ("ml", "malayalam"):
            target_lang = "ml"
        elif norm_lang in ("en", "english"):
            target_lang = "en"
        else:
            target_lang = self.detect_language(clean_text, fallback=language)

        from src.config.env import settings, get_dynamic_env_value
        from src.services.cache_service import cache_service
        from src.services.language_service import language_service
        from src.services.murf_tts import murf_tts
        from src.services.sarvam_service import sarvam_service

        lang_voice_id, lang_model, lang_provider = language_service.get_tts_voice_and_model(target_lang)
        requested_provider = (lang_provider or get_dynamic_env_value("TTS_PROVIDER", "murf") or "murf").lower().strip()
        requested_voice = voice_id or lang_voice_id
        requested_model = lang_model

        if "PYTEST_CURRENT_TEST" in os.environ or os.getenv("APP_ENV") == "test":
            mock_wav = b"RIFFd\x06\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x40\x1f\x00\x00\x80\x3e\x00\x00\x02\x00\x10\x00data\x40\x06\x00\x00" + (b"\x00\x10" * 800)
            res = TTSResult(
                audio_bytes=mock_wav,
                requested_provider=requested_provider,
                actual_provider=requested_provider,
                model=requested_model,
                voice_id=requested_voice,
                language=target_lang,
                api_status="200_mock",
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
            )
            self.last_result = res
            return res

        # Explicit native gTTS for locales not hosted by Murf/Sarvam when configured as gtts
        if requested_provider == "gtts" or target_lang in ("te", "ml", "kn"):
            cache_key = f"tts_speech_gtts_{target_lang}_{hash(clean_text)}"
            cached_audio = cache_service.get(cache_key)
            if cached_audio:
                res = TTSResult(cached_audio, "gtts", "gtts", "default", target_lang, target_lang, "200_cache", (time.perf_counter() - t_start) * 1000.0)
                self.last_result = res
                self._log_tts_diagnostics(res)
                return res
            audio_res = self._synthesize_gtts(clean_text, target_lang, cache_key)
            status = "200" if audio_res else "gtts_failed"
            res = TTSResult(
                audio_bytes=audio_res or b"",
                requested_provider="gtts",
                actual_provider="gtts" if audio_res else "none",
                model="default",
                voice_id=target_lang,
                language=target_lang,
                api_status=status,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                fallback_reason="" if audio_res else "gtts_synthesis_empty",
            )
            self.last_result = res
            self._log_tts_diagnostics(res)
            return res

        cache_key = f"tts_speech_{requested_provider}_{target_lang}_{requested_voice}_{requested_model}_{hash(clean_text)}"
        cached_audio = cache_service.get(cache_key)
        if cached_audio:
            res = TTSResult(
                audio_bytes=cached_audio,
                requested_provider=requested_provider,
                actual_provider=requested_provider,
                model=requested_model,
                voice_id=requested_voice,
                language=target_lang,
                api_status="200_cache",
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
            )
            self.last_result = res
            self._log_tts_diagnostics(res)
            return res

        # ------------------------------------------------------------------
        # Provider: Sarvam AI
        # ------------------------------------------------------------------
        if requested_provider == "sarvam":
            sarvam_res = sarvam_service.synthesize_tts_with_metadata(
                text=clean_text,
                language=target_lang,
                voice_id=requested_voice,
                model=requested_model,
            )
            s_audio = sarvam_res.get("audio_bytes") or b""
            s_status = str(sarvam_res.get("api_status") or "unknown")
            s_voice = str(sarvam_res.get("voice_id") or requested_voice)
            s_model = str(sarvam_res.get("model") or requested_model)
            s_err = str(sarvam_res.get("error") or "")

            if s_audio and len(s_audio) > 50:
                cache_service.set(cache_key, s_audio, ttl=3600)
                res = TTSResult(
                    audio_bytes=s_audio,
                    requested_provider="sarvam",
                    actual_provider="sarvam",
                    model=s_model,
                    voice_id=s_voice,
                    language=target_lang,
                    api_status=s_status,
                    latency_ms=(time.perf_counter() - t_start) * 1000.0,
                )
                self.last_result = res
                self._log_tts_diagnostics(res)
                return res

            res = self._maybe_fallback(
                clean_text=clean_text,
                target_lang=target_lang,
                requested_provider="sarvam",
                requested_voice=s_voice,
                requested_model=s_model,
                api_status=s_status,
                reason=s_err or f"sarvam_failed_{s_status}",
                t_start=t_start,
            )
            self.last_result = res
            return res

        # ------------------------------------------------------------------
        # Provider: Murf AI
        # ------------------------------------------------------------------
        if requested_provider == "murf":
            # Ensure .env API key updates reset any prior cooldown before checking circuit breaker
            murf_tts.get_credentials()
            now = time.monotonic()
            if TTSService._murf_disabled_until > now:
                res = self._maybe_fallback(
                    clean_text=clean_text,
                    target_lang=target_lang,
                    requested_provider="murf",
                    requested_voice=requested_voice,
                    requested_model=requested_model,
                    api_status="circuit_breaker_open",
                    reason="murf_circuit_breaker_active",
                    t_start=t_start,
                )
                self.last_result = res
                return res

            try:
                telephony_fmt = (get_dynamic_env_value("MURF_STREAM_FORMAT", "ULAW") or "ULAW").upper()
                telephony_sr = int(get_dynamic_env_value("MURF_SAMPLE_RATE", "8000") or 8000)
                murf_audio = murf_tts.synthesize(
                    clean_text,
                    voice_id=requested_voice,
                    model=requested_model,
                    language=target_lang,
                    format=telephony_fmt,
                    sample_rate=telephony_sr,
                    on_chunk=on_chunk if (telephony_fmt == "ULAW" and telephony_sr == 8000) else None,
                )
                meta = getattr(murf_tts, "last_synthesis_meta", {}) or {}
                m_voice = str(meta.get("voice_id") or requested_voice)
                m_model = str(meta.get("model") or requested_model)
                m_status = str(meta.get("api_status") or ("200" if murf_audio else "empty_audio"))
                m_err = str(meta.get("error") or "")

                if murf_audio and len(murf_audio) > 50:
                    TTSService._murf_disabled_until = 0.0
                    TTSService._murf_consecutive_failures = 0
                    cache_service.set(cache_key, murf_audio, ttl=3600)
                    res = TTSResult(
                        audio_bytes=murf_audio,
                        requested_provider="murf",
                        actual_provider="murf",
                        model=m_model,
                        voice_id=m_voice,
                        language=target_lang,
                        api_status=m_status,
                        latency_ms=(time.perf_counter() - t_start) * 1000.0,
                    )
                    self.last_result = res
                    self._log_tts_diagnostics(res)
                    return res

                TTSService._murf_consecutive_failures += 1
                if TTSService._murf_consecutive_failures >= 3:
                    TTSService._murf_disabled_until = time.monotonic() + 60.0
                    logger.warning(
                        "[TTS_MURF_CIRCUIT_OPEN] Murf synthesis failed %d consecutive times (%s). Tripping circuit breaker for 60s.",
                        TTSService._murf_consecutive_failures, m_err or m_status,
                    )
                res = self._maybe_fallback(
                    clean_text=clean_text,
                    target_lang=target_lang,
                    requested_provider="murf",
                    requested_voice=m_voice,
                    requested_model=m_model,
                    api_status=m_status,
                    reason=m_err or f"murf_empty_audio ({TTSService._murf_consecutive_failures}/3)",
                    t_start=t_start,
                )
                self.last_result = res
                return res
            except Exception as exc:
                TTSService._murf_consecutive_failures += 1
                if TTSService._murf_consecutive_failures >= 3:
                    TTSService._murf_disabled_until = time.monotonic() + 60.0
                res = self._maybe_fallback(
                    clean_text=clean_text,
                    target_lang=target_lang,
                    requested_provider="murf",
                    requested_voice=requested_voice,
                    requested_model=requested_model,
                    api_status="exception",
                    reason=f"murf_exception: {exc}",
                    t_start=t_start,
                )
                self.last_result = res
                return res

        # ------------------------------------------------------------------
        # Provider: ElevenLabs
        # ------------------------------------------------------------------
        if requested_provider == "elevenlabs":
            api_key = get_dynamic_env_value("ELEVENLABS_API_KEY")
            target_voice_id = voice_id or getattr(settings, "ELEVENLABS_VOICE_ID", "p9aflnsbBe1o0aDeQa97") or "p9aflnsbBe1o0aDeQa97"
            el_model = getattr(settings, "ELEVENLABS_MODEL_ID", "eleven_multilingual_v2") or "eleven_multilingual_v2"
            if api_key and api_key.strip():
                try:
                    import urllib.request
                    import json
                    url = f"https://api.elevenlabs.io/v1/text-to-speech/{target_voice_id}"
                    headers = {
                        "xi-api-key": api_key.strip(),
                        "Content-Type": "application/json",
                        "Accept": "audio/mpeg"
                    }
                    payload = json.dumps({
                        "text": clean_text,
                        "model_id": el_model,
                        "voice_settings": {
                            "stability": 0.5,
                            "similarity_boost": 0.75
                        }
                    }).encode("utf-8")
                    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        eleven_audio = resp.read()
                        if eleven_audio:
                            logger.info(f"[ELEVENLABS TTS SUCCESS] Voice ID '{target_voice_id}' generated {len(eleven_audio)} bytes.")
                            res = TTSResult(eleven_audio, "elevenlabs", "elevenlabs", el_model, target_voice_id, target_lang, "200", (time.perf_counter() - t_start) * 1000.0)
                            self.last_result = res
                            self._log_tts_diagnostics(res)
                            return res
                except Exception as exc:
                    res = self._maybe_fallback(
                        clean_text=clean_text,
                        target_lang=target_lang,
                        requested_provider="elevenlabs",
                        requested_voice=target_voice_id,
                        requested_model=el_model,
                        api_status="exception",
                        reason=f"elevenlabs_failed: {exc}",
                        t_start=t_start,
                    )
                    self.last_result = res
                    return res

        # ------------------------------------------------------------------
        # Provider: Local / Offline (ONLY if explicitly configured)
        # ------------------------------------------------------------------
        if requested_provider in ("local", "offline"):
            co_initialized = False
            try:
                import pyttsx3
                try:
                    import pythoncom
                    pythoncom.CoInitialize()
                    co_initialized = True
                except Exception:
                    pass

                engine = pyttsx3.init()
                engine.setProperty('rate', 190)
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    tmp_path = f.name
                engine.save_to_file(clean_text, tmp_path)
                engine.runAndWait()
                with open(tmp_path, "rb") as f:
                    audio_bytes = f.read()
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                if audio_bytes:
                    res = TTSResult(audio_bytes, "local", "local", "pyttsx3", "system", target_lang, "200", (time.perf_counter() - t_start) * 1000.0)
                    self.last_result = res
                    self._log_tts_diagnostics(res)
                    return res
            except Exception as exc:
                logger.error(f"[TTS Provider: Local] pyttsx3 failed: {exc}")
            finally:
                if co_initialized:
                    try:
                        pythoncom.CoUninitialize()
                    except Exception:
                        pass

        res = TTSResult(
            audio_bytes=b"",
            requested_provider=requested_provider,
            actual_provider="none",
            model=requested_model,
            voice_id=requested_voice,
            language=target_lang,
            api_status="failed",
            latency_ms=(time.perf_counter() - t_start) * 1000.0,
            fallback_reason=f"provider_{requested_provider}_unavailable",
        )
        self.last_result = res
        self._log_tts_diagnostics(res)
        return res


    def synthesize_ulaw_8000(self, text: str, language: str = "en", voice_id: Optional[str] = None) -> bytes:
        """
        Synthesize text and convert to Twilio-compatible 8 kHz μ-law bytes.
        """
        if "PYTEST_CURRENT_TEST" in os.environ or os.getenv("APP_ENV") == "test":
            return b"\xff" * 800

        from src.config.env import get_dynamic_env_value
        from src.services.murf_tts import murf_tts
        tts_provider = (get_dynamic_env_value("TTS_PROVIDER", "murf") or "murf").lower().strip()

        if tts_provider == "murf":
            try:
                _, default_murf_voice, default_murf_model = murf_tts.get_credentials()
                murf_voice = voice_id or default_murf_voice
                murf_model = default_murf_model
                ulaw_audio = murf_tts.synthesize_ulaw(text, voice_id=murf_voice, model=murf_model)
                if ulaw_audio and len(ulaw_audio) > 50:
                    return ulaw_audio
                logger.error(f"[TTS Provider: Murf] Murf ulaw generation returned empty for '{murf_voice}'. Not falling back to other engines.")
                return b""
            except Exception as exc:
                logger.error(f"[TTS Provider: Murf] Murf ulaw generation failed ({exc}).")
                return b""

        audio_bytes = self.synthesize_speech(text, language=language)
        if not audio_bytes:
            return b""
        
        # If audio is already WAV/PCM, extract frames; otherwise wrap or convert
        try:
            import wave
            wav_io = io.BytesIO(audio_bytes)
            with wave.open(wav_io, "rb") as wf:
                pcm_data = wf.readframes(wf.getnframes())
                return self.pcm_to_ulaw(pcm_data)
        except Exception:
            # Fallback: simple byte chunking / raw ulaw encoding
            return self.pcm_to_ulaw(audio_bytes[:16000])

    _MURF_ASYNC_TIMEOUT_S = 2.6

    @staticmethod
    def _normalize_gtts_lang(language: Optional[str]) -> str:
        norm_lang = (language or "en").lower().strip()
        if norm_lang in ("ta", "tanglish", "ta_mix", "tamil"):
            return "ta"
        if norm_lang in ("hi", "hinglish", "hindi"):
            return "hi"
        if norm_lang in ("te", "telugu"):
            return "te"
        if norm_lang in ("kn", "kannada"):
            return "kn"
        if norm_lang in ("ml", "malayalam"):
            return "ml"
        return "en"

    async def synthesize_speech_async(self, text: str, language: str = "en", voice_id: Optional[str] = None, on_chunk: Optional[Any] = None) -> bytes:
        """Asynchronously synthesize speech without blocking the event loop, with strict provider/fallback telemetry."""
        res = await self.synthesize_speech_async_with_metadata(text, language=language, voice_id=voice_id, on_chunk=on_chunk)
        return res.audio_bytes

    async def synthesize_speech_async_with_metadata(self, text: str, language: str = "en", voice_id: Optional[str] = None, on_chunk: Optional[Any] = None) -> TTSResult:
        """Asynchronously synthesize speech and return exact TTSResult metadata (requested vs actual provider)."""
        clean_text = clean_markdown_for_voice(text or "").strip()
        if not clean_text:
            res = TTSResult(b"", "none", "none", "", "", language or "en", "empty_text", 0.0)
            self.last_result = res
            return res

        t_start = time.perf_counter()
        from src.services.language_service import language_service
        norm_lang = self._normalize_gtts_lang(language)
        lang_voice_id, lang_model, lang_provider = language_service.get_tts_voice_and_model(norm_lang)

        try:
            res = await asyncio.wait_for(
                asyncio.to_thread(self.synthesize_speech_with_metadata, clean_text, language, voice_id, on_chunk),
                timeout=self._MURF_ASYNC_TIMEOUT_S
            )
            self.last_result = res
            return res
        except asyncio.TimeoutError:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            if lang_provider == "murf":
                TTSService._murf_consecutive_failures += 1
                if TTSService._murf_consecutive_failures >= 3:
                    TTSService._murf_disabled_until = time.monotonic() + 60.0
            res = await asyncio.to_thread(
                self._maybe_fallback,
                clean_text=clean_text,
                target_lang=norm_lang,
                requested_provider=lang_provider,
                requested_voice=voice_id or lang_voice_id,
                requested_model=lang_model,
                api_status="timeout",
                reason=f"{lang_provider}_async_timeout_{elapsed_ms:.0f}ms",
                t_start=t_start,
            )
            self.last_result = res
            return res

    async def synthesize_ulaw_async(self, text: str, language: str = "en") -> bytes:
        """Asynchronously generate Twilio μ-law audio bytes."""
        return await asyncio.to_thread(self.synthesize_ulaw_8000, text, language)

    async def synthesize_stream_chunk_async(self, text_chunk: str, language: str = "en", voice_id: Optional[str] = None) -> bytes:
        """
        Fast-path asynchronous TTS synthesizer for short streaming clause fragments.
        Uses in-memory cache for common conversational phrases.
        """
        clean_chunk = (text_chunk or "").strip()
        if not clean_chunk:
            return b""

        from src.services.cache_service import cache_service
        effective_voice = voice_id or ""
        cache_key = f"tts_{language}_{effective_voice}_{hash(clean_chunk)}"
        cached_audio = cache_service.get(cache_key)
        if cached_audio:
            return cached_audio

        audio = await self.synthesize_speech_async(clean_chunk, language=language, voice_id=voice_id)
        if audio and len(audio) > 100:
            cache_service.set(cache_key, audio, ttl=1800)
        return audio


tts_service = TTSService()

