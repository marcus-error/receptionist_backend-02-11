"""
Deepgram Real-Time Streaming STT Service.

Provides:
1. `DeepgramStreamingSession`: One real-time WebSocket streaming connection per active call.
   - Continuously receives PCM16 8000Hz mono audio from customer RTP.
   - Emits real-time interim results (CUSTOMER_PARTIAL).
   - Emits speech_final / endpointed results (CUSTOMER_FINAL).
   - Handles keepalive, automatic reconnection, and clean teardown.
2. `DeepgramRestSTT`: One-shot REST transcription helper.
"""

import asyncio
import json
import logging
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional
import websockets

from src.config.env import settings
from src.utils.text_sanitizer import clean_transcript_text

logger = logging.getLogger(__name__)


def get_deepgram_api_key() -> str:
    """Retrieve Deepgram API key dynamically from .env / environment / settings."""
    from src.config.env import get_dynamic_env_value
    key = get_dynamic_env_value("DEEPGRAM_API_KEY", "") or ""
    return str(key).strip()


def normalize_deepgram_language(lang: Optional[str]) -> str:
    """Normalize language code to ISO 639-1 code accepted by Deepgram Nova-3."""
    if not lang:
        return "en"
    raw = str(lang).lower().strip()
    if raw.startswith("ta") or raw.startswith("tam"):
        return "ta"
    elif raw.startswith("hi") or raw.startswith("hin"):
        return "hi"
    elif raw.startswith("te") or raw.startswith("tel"):
        return "te"
    elif raw.startswith("kn") or raw.startswith("kan"):
        return "kn"
    elif raw.startswith("en") or raw.startswith("eng"):
        return "en"
    return raw


class DeepgramStreamingSession:
    """
    Per-call Deepgram WebSocket real-time streaming STT session.
    
    Streams raw Linear16 8kHz mono PCM audio chunks continuously as they arrive from RTP.
    Yields interim results and final endpointed transcriptions with low conversational latency.
    """

    def __init__(
        self,
        call_id: str,
        on_partial: Optional[Callable[[str, str, float], Any]] = None,
        on_final: Optional[Callable[[str, str, Dict[str, Any]], Any]] = None,
        on_error: Optional[Callable[[str, Exception], Any]] = None,
        sample_rate: int = 8000,
        model: str = "nova-3",
        endpointing_ms: Optional[int] = None,
        utterance_end_ms: Optional[int] = None,
        organization_id: Optional[int] = None,
        keywords: Optional[List[str]] = None,
        language: Optional[str] = None,
    ):
        self.call_id = call_id
        self.on_partial = on_partial
        self.on_final = on_final
        self.on_error = on_error
        self.sample_rate = sample_rate
        self.organization_id = organization_id
        self.keywords = keywords or []
        self.model = model or getattr(settings, "DEEPGRAM_MODEL", "nova-3") or "nova-3"
        self.language = normalize_deepgram_language(language or getattr(settings, "DEEPGRAM_LANGUAGE", "en") or "en")
        raw_endpointing = endpointing_ms if endpointing_ms is not None else (getattr(settings, "DEEPGRAM_ENDPOINTING_MS", 300) or 300)
        self.endpointing_ms = max(150, min(800, int(raw_endpointing)))
        raw_u_end = utterance_end_ms if utterance_end_ms is not None else (getattr(settings, "DEEPGRAM_UTTERANCE_END_MS", 1000) or 1000)
        # Deepgram Streaming API strictly requires utterance_end_ms >= 1000 ms (rejects < 1000 with HTTP 400);
        # sub-second turn endpointing is handled by endpointing_ms (250 ms).
        self.utterance_end_ms = max(1000, min(2000, int(raw_u_end)))

        self._audio_queue: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._ws = None
        self._connected = False
        self._running = False
        self._tasks: list = []
        self._reconnect_count = 0
        self._max_reconnects = 5
        # Mutex: only one _reconnect() may run at a time to prevent concurrent recv() race
        self._reconnect_lock: Optional[asyncio.Lock] = None

        # Turn and utterance lifecycle state
        self._utterance_counter = 100
        self._current_utt_id = f"utt_{self._utterance_counter}"
        self._utterance_start_time: Optional[float] = None
        self._first_partial_time: Optional[float] = None
        self._speech_endpoint_time: Optional[float] = None
        self._audio_bytes_sent_in_utterance = 0
        self._current_turn_transcript = ""
        self._accumulated_finals: list = []
        self._last_partial_text = ""
        self._last_partial_time = 0.0
        self._turn_finalized = False
        self._debounce_task: Optional[asyncio.Task] = None
        self._last_final_text = ""
        self._last_final_time = 0.0
        self._recent_final_text = ""
        self._recent_final_time = 0.0
        self._processed_final_utt_ids: set = set()
        self._utterance_states: Dict[str, str] = {}
        self._last_detected_language = self.language
        self._last_turn_confidence = 1.0
        self._current_partial_count: int = 0
        self._incomplete_hold_count: int = 0
        self._fallback_active: bool = False
        self._last_audio_sent_time = time.monotonic()

        logger.info(
            f"[DEEPGRAM_SESSION_INITIALIZED] call_id={self.call_id} model={self.model} "
            f"language={self.language} sample_rate={self.sample_rate} endpointing={self.endpointing_ms}ms"
        )

    def _set_utt_state(self, utt_id: str, state: str) -> None:
        self._utterance_states[utt_id] = state
        if len(self._utterance_states) > 250:
            oldest = next(iter(self._utterance_states))
            if oldest != self._current_utt_id:
                self._utterance_states.pop(oldest, None)

    @staticmethod
    def _is_complete_conversational_question(txt: str) -> bool:
        """
        Return True for valid complete conversational questions (e.g. 'Did you catch that?',
        'You are calling from?', 'Where are you calling from?', 'Who are you calling for?').
        """
        cleaned = (txt or "").strip()
        if not cleaned:
            return False
        has_qmark = cleaned.endswith("?")
        low = re.sub(r'[.!?,]+$', '', cleaned.lower()).strip()
        words = low.split()
        if len(words) < 2:
            return False

        # Explicit incomplete prompts that look like requests for continuation
        if " ".join(words[-3:]) in {"tell me about", "please tell me"} or " ".join(words[-2:]) in {"please tell", "tell about"}:
            return False

        if has_qmark:
            return True

        if len(words) < 3:
            return False

        wh_starters = {"who", "what", "where", "when", "why", "which", "how", "whose", "whom"}
        stranded_preps = {"from", "for", "with", "to", "at", "in", "on", "about", "by"}

        if words[0] in wh_starters and words[-1] in stranded_preps:
            return True
        if words[-1] in stranded_preps and (
            " ".join(words[:2]) in {"you are", "are you", "may i", "can i", "could you", "would you"}
        ):
            return True
        return False

    @staticmethod
    def _is_incomplete_trailing_clause(txt: str) -> bool:
        """Detect dangling incomplete clauses ('So this is', 'Yeah. Please tell', 'book the', 'Can you please')."""
        cleaned = (txt or "").strip()
        if not cleaned:
            return False
        if "@" in cleaned or len(re.sub(r'\D', '', cleaned)) >= 7:
            return False
        if DeepgramStreamingSession._is_complete_conversational_question(cleaned):
            return False
        low = re.sub(r'[.!?,]+$', '', cleaned.lower()).strip()
        words = low.split()
        raw_words = re.sub(r'[.!?,]+$', '', cleaned).strip().split()
        if not words:
            return False
        # Preserve uppercase single-letter identifiers/labels (e.g. 'Hello from A', 'Plan A')
        if words[-1] == "a" and raw_words and raw_words[-1] == "A":
            return False
        if words[-1] in {"the", "a", "an", "to", "for", "of", "in", "on", "at", "with", "from", "about", "my", "your", "our", "and", "or", "if", "that", "which", "is", "are"}:
            return True
        if len(words) >= 2 and " ".join(words[-2:]) in {
            "are you", "can you", "could you", "would you", "will you",
            "want to", "like to", "need to", "tell me", "please tell",
            "you please", "i want", "this is", "so this"
        }:
            return True
        return False

    @staticmethod
    def _is_non_meaningful_fragment(txt: str, confidence: float = 1.0, duration_s: float = 1.0) -> bool:
        """
        Return True only for genuinely incomplete noise fragments ('So this is', 'Yeah. Please tell')
        while ALWAYS preserving short meaningful answers ('Yes', 'No', 'Okay', names).
        """
        cleaned = (txt or "").strip()
        if not cleaned:
            return True
        low = re.sub(r'[.!?,]+$', '', cleaned.lower()).strip()
        words = low.split()
        if not words:
            return True
        valid_short = {"yes", "yeah", "yep", "no", "nope", "okay", "ok", "sure", "hello", "hi", "hey", "bye", "thanks", "thank", "good", "fine", "today", "tomorrow"}
        if words[0] in valid_short and len(words) == 1:
            return False
        if DeepgramStreamingSession._is_incomplete_trailing_clause(cleaned) and len(words) <= 4:
            return True
        if confidence < 0.35 and duration_s < 0.25 and len(words) <= 2 and not any(w in valid_short for w in words):
            return True
        return False

    def _get_reconnect_lock(self) -> asyncio.Lock:
        if self._reconnect_lock is None:
            self._reconnect_lock = asyncio.Lock()
        return self._reconnect_lock

    def reset_turn(self, clear_audio_queue: bool = True):
        """Reset turn buffers and debounce timer cleanly when AI speaks or between turns."""
        debounce = getattr(self, "_debounce_task", None)
        if debounce and not debounce.done():
            debounce.cancel()
        self._debounce_task = None
        self._first_partial_time = None
        self._utterance_start_time = None
        self._speech_endpoint_time = None
        self._audio_bytes_sent_in_utterance = 0
        self._current_turn_transcript = ""
        self._accumulated_finals = []
        self._last_partial_text = ""
        self._last_partial_time = 0.0
        self._current_partial_count = 0
        self._incomplete_hold_count = 0
        self._turn_finalized = False
        self._last_final_text = ""
        self._last_final_time = 0.0
        if clear_audio_queue:
            q = getattr(self, "_audio_queue", None)
            if q is not None:
                while not q.empty():
                    try:
                        q.get_nowait()
                    except Exception:
                        break
        logger.info(f"[DEEPGRAM_SESSION_RESET] call_id={self.call_id} clear_audio_queue={clear_audio_queue}")

    def note_external_final(self, transcript: str) -> None:
        """Record a final transcript handled by fallback STT so reconnected Deepgram will not re-process it."""
        cleaned = clean_transcript_text(transcript or "")
        if not cleaned:
            return
        self._last_final_text = cleaned
        self._last_final_time = time.monotonic()
        self._turn_finalized = True
        self._current_turn_transcript = ""
        self._accumulated_finals = []
        self._last_partial_text = ""
        self._last_partial_time = 0.0
        self._current_partial_count = 0

    def _build_ws_url(self, include_keyterms: bool = True, override_model: Optional[str] = None) -> str:
        """Build the Deepgram WebSocket URL with numerals, smart format, and dynamic org keywords."""
        lang_code = normalize_deepgram_language(getattr(self, 'language', 'en'))
        model_name = override_model or self.model
        safe_u_end = max(1000, int(getattr(self, "utterance_end_ms", 1000) or 1000))
        base_url = (
            f"wss://api.deepgram.com/v1/listen"
            f"?encoding=linear16"
            f"&sample_rate={self.sample_rate}"
            f"&channels=1"
            f"&model={model_name}"
            f"&language={lang_code}"
            f"&interim_results=true"
            f"&endpointing={self.endpointing_ms}"
            f"&utterance_end_ms={safe_u_end}"
            f"&vad_events=true"
            f"&smart_format=true"
            f"&punctuate=true"
            f"&numerals=true"
        )
        # Deepgram Nova-3 and multilingual endpoints reject 'keywords' with HTTP 400
        is_multilingual_or_nova3 = ('nova-3' in str(model_name))
        if not include_keyterms:
            return base_url
        kw_list = [
            "Aminoid:5", "Aminoid AI:5", "Sanjay:4",
            "tomorrow:4", "morning:3", "afternoon:3",
            "HRMS:4", "Payroll:4",
        ] + list(self.keywords)
        if self.organization_id:
            try:
                from src.services.booking_state_service import booking_state_service
                org_kws = booking_state_service.get_organization_services_and_departments(self.organization_id) or []
                for okw in org_kws:
                    if okw not in kw_list:
                        kw_list.append(okw)
            except Exception:
                pass
        import urllib.parse
        if is_multilingual_or_nova3:
            language_terms = ["Tamil", "English", "Hindi", "Kannada", "Telugu"]
            kt_params = [f"&keyterm={urllib.parse.quote(term)}" for term in language_terms]
            if kw_list:
                for kw in kw_list[:20]:
                    raw_term = str(kw).split(":")[0]
                    clean_kw = re.sub(r'[^a-zA-Z0-9\s]', '', raw_term).strip()
                    if clean_kw and len(clean_kw) >= 3 and clean_kw not in language_terms:
                        kt_params.append(f"&keyterm={urllib.parse.quote(clean_kw)}")
            base_url += "".join(kt_params)
        elif kw_list:
            kw_params = []
            for kw in kw_list[:20]:
                parts = str(kw).split(":", 1)
                clean_kw = re.sub(r'[^a-zA-Z0-9\s]', '', parts[0]).strip()
                boost = parts[1].strip() if len(parts) > 1 and parts[1].strip().isdigit() else "2"
                if clean_kw and len(clean_kw) >= 3:
                    kw_params.append(f"&keywords={urllib.parse.quote(clean_kw)}:{boost}")
            if kw_params:
                base_url += "".join(kw_params)
        return base_url

    async def _connect_ws(self) -> bool:
        """Establish or re-establish the Deepgram WebSocket connection. Returns True on success."""
        api_key = get_deepgram_api_key()
        if not api_key:
            logger.error(f"[DEEPGRAM_ERROR] call_id={self.call_id} error='DEEPGRAM_API_KEY is missing'")
            logger.error(f"[STT_CONNECTION_STATUS] call_id={self.call_id} connected=False reason='missing_api_key'")
            return False

        headers = {"Authorization": f"Token {api_key}"}
        candidate_urls = [
            (self._build_ws_url(include_keyterms=True), self.model),
            (self._build_ws_url(include_keyterms=False), self.model),
            (self._build_ws_url(include_keyterms=False, override_model="nova-2"), "nova-2"),
        ]
        # Deduplicate while preserving order
        seen_urls = set()
        unique_candidates = []
        for u, m in candidate_urls:
            if u not in seen_urls:
                seen_urls.add(u)
                unique_candidates.append((u, m))

        last_exc = None
        last_url = unique_candidates[0][0]
        for idx, (url, active_model) in enumerate(unique_candidates):
            last_url = url
            t0 = time.monotonic()
            try:
                self._ws = await websockets.connect(
                    url,
                    additional_headers=headers,
                    open_timeout=5.0,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=5,
                )
                self._connected = True
                self._last_audio_sent_time = time.monotonic()
                connect_dur_ms = round((time.monotonic() - t0) * 1000)
                logger.info(
                    f"[DEEPGRAM_STREAM_CONNECTED] call_id={self.call_id} model={active_model} "
                    f"sample_rate={self.sample_rate} endpointing={self.endpointing_ms}ms "
                    f"utterance_end_ms={max(1000, self.utterance_end_ms)}ms "
                    f"connect_ms={connect_dur_ms} reconnect_count={self._reconnect_count}"
                )
                logger.info(
                    f"[STT_CONNECTION_STATUS] call_id={self.call_id} connected=True model={active_model} "
                    f"language={getattr(self, 'language', 'multi')} connect_ms={connect_dur_ms}"
                )
                return True
            except Exception as exc:
                last_exc = exc
                resp_obj = getattr(exc, "response", None)
                body_detail = ""
                if resp_obj is not None and getattr(resp_obj, "body", None):
                    try:
                        body_detail = f" body={bytes(resp_obj.body).decode('utf-8', errors='replace')}"
                    except Exception:
                        pass
                logger.warning(
                    f"[DEEPGRAM_CONNECT_RETRY] call_id={self.call_id} attempt={idx + 1}/{len(unique_candidates)} "
                    f"model={active_model} error='{exc}'{body_detail}"
                )

        self._connected = False
        self._ws = None
        err_l = str(last_exc or "").lower()
        is_dns_err = "getaddrinfo" in err_l or "gaierror" in err_l or "name or service not known" in err_l
        logger.error(
            f"[DEEPGRAM_CONNECT_FAIL] call_id={self.call_id} error='{last_exc}' "
            f"dns_failure={is_dns_err} reconnect_count={self._reconnect_count}"
        )
        logger.error(
            f"[STT_CONNECTION_STATUS] call_id={self.call_id} connected=False provider=deepgram "
            f"dns_failure={is_dns_err} error='{last_exc}' url='{last_url}'"
        )
        return False

    async def _reconnect(self) -> bool:
        """Attempt to reconnect the Deepgram WebSocket after a disconnect.

        Uses _reconnect_lock so that only ONE reconnect attempt runs at a time.
        If another reconnect is already in progress, the caller silently returns.
        Returns True on successful reconnect, False otherwise.
        """
        if not self._running:
            return False

        # Guard: if reconnect already running, skip — the existing one will restart the loops
        if self._reconnect_lock is not None and self._reconnect_lock.locked():
            logger.debug(f"[DEEPGRAM_RECONNECT_SKIP] call_id={self.call_id} reconnect already in progress")
            return False

        logger.info(f"[DEEPGRAM_RECONNECT_STARTED] call_id={self.call_id} attempt={self._reconnect_count + 1}/{self._max_reconnects}")

        async with self._get_reconnect_lock():
            if not self._running:
                return False

            self._connected = False

            # Cancel all existing tasks cleanly before touching the WebSocket
            try:
                current = asyncio.current_task()
            except RuntimeError:
                current = None
            pending = [t for t in self._tasks if t is not current and not t.done()]
            for t in pending:
                t.cancel()
            if pending:
                try:
                    await asyncio.wait(pending, timeout=0.5)
                except Exception:
                    pass
            self._tasks.clear()

            # Close old WebSocket cleanly
            if self._ws:
                try:
                    await self._ws.close()
                except Exception:
                    pass
                self._ws = None

            # Preserve recent queued audio when fallback is inactive so no brief-disconnect speech is dropped;
            # only flush frames if fallback already owns audio handling.
            if self._fallback_active:
                while not self._audio_queue.empty():
                    try:
                        self._audio_queue.get_nowait()
                    except Exception:
                        break
            else:
                while self._audio_queue.qsize() > 75:
                    try:
                        self._audio_queue.get_nowait()
                    except Exception:
                        break

            # Reset transient partial state without wiping last_final dedup history
            saved_last_text = getattr(self, "_last_final_text", "")
            saved_last_time = getattr(self, "_last_final_time", 0.0)
            self.reset_turn(clear_audio_queue=False)
            self._last_final_text = saved_last_text
            self._last_final_time = saved_last_time

            backoffs = (0.4, 0.8, 1.5, 3.0, 5.0)
            while self._running and self._reconnect_count < self._max_reconnects:
                self._reconnect_count += 1
                backoff = backoffs[min(self._reconnect_count - 1, len(backoffs) - 1)]
                logger.info(
                    f"[DEEPGRAM_RECONNECT] call_id={self.call_id} attempt={self._reconnect_count}/{self._max_reconnects} "
                    f"backoff={backoff:.1f}s"
                )
                await asyncio.sleep(backoff)

                if not self._running:
                    return False

                if await self._connect_ws():
                    self._fallback_active = False
                    # Re-launch send, recv, and keepalive loops only after lock is still held (no race)
                    send_task = asyncio.create_task(self._send_loop(), name=f"dg_send_{self.call_id}")
                    recv_task = asyncio.create_task(self._recv_loop(), name=f"dg_recv_{self.call_id}")
                    keepalive_task = asyncio.create_task(self._keepalive_loop(), name=f"dg_keepalive_{self.call_id}")
                    self._tasks = [send_task, recv_task, keepalive_task]
                    logger.info(
                        f"[STT_CONNECTION_STATUS] call_id={self.call_id} connected=True provider=deepgram "
                        f"recovery_attempt={self._reconnect_count}"
                    )
                    logger.info(f"[DEEPGRAM_RECONNECT_SUCCEEDED] call_id={self.call_id} attempt={self._reconnect_count}")
                    logger.info(f"[DEEPGRAM_RECONNECTED] call_id={self.call_id} attempt={self._reconnect_count}")
                    return True

            logger.error(
                f"[STT_CONNECTION_STATUS] call_id={self.call_id} connected=False provider=fallback_local "
                f"reason='reconnect_exhausted'"
            )
            logger.error(
                f"[DEEPGRAM_RECONNECT_FAILED] call_id={self.call_id} "
                f"max_reconnects={self._max_reconnects} reached — fallback STT remains active"
            )
            logger.error(
                f"[DEEPGRAM_RECONNECT_EXHAUSTED] call_id={self.call_id} "
                f"max_reconnects={self._max_reconnects} reached — fallback STT remains active"
            )
            return False

    async def switch_language(self, new_lang: str) -> bool:
        """
        Dynamically update the STT language mid-call.
        Re-establishes the Deepgram WebSocket stream with the new language query parameter
        without losing active call state.
        """
        target_lang = normalize_deepgram_language(new_lang)
        if getattr(self, "language", None) == target_lang and self._connected:
            logger.info(
                f"\n[STT_LANGUAGE]"
                f"\n  call_id={self.call_id}"
                f"\n  provider=deepgram"
                f"\n  model={self.model}"
                f"\n  requested_language={new_lang}"
                f"\n  actual_session_language_configuration={self.language}"
                f"\n  reconnect_count={self._reconnect_count}"
                f"\n  switch_success=True"
            )
            return True

        prev_lang = getattr(self, "language", "en")
        logger.info(f"[DEEPGRAM_LANG_SWITCH] call_id={self.call_id} switching language: '{prev_lang}' -> '{target_lang}'")
        self.language = target_lang

        async with self._get_reconnect_lock():
            if not self._running:
                logger.info(
                    f"\n[STT_LANGUAGE]"
                    f"\n  call_id={self.call_id}"
                    f"\n  provider=deepgram"
                    f"\n  model={self.model}"
                    f"\n  requested_language={target_lang}"
                    f"\n  actual_session_language_configuration={self.language}"
                    f"\n  reconnect_count={self._reconnect_count}"
                    f"\n  switch_success=False"
                )
                return False

            self._connected = False

            # Cancel existing send/recv tasks safely (never cancel the current executing task)
            try:
                current_task = asyncio.current_task()
            except RuntimeError:
                current_task = None
            pending = [t for t in self._tasks if t is not current_task and not t.done()]
            for t in pending:
                t.cancel()
            if pending:
                try:
                    await asyncio.wait(pending, timeout=0.5)
                except Exception:
                    pass
            self._tasks.clear()

            # Close old WebSocket cleanly
            if self._ws:
                try:
                    await self._ws.close()
                except Exception:
                    pass
                self._ws = None

            # Preserve audio queue and reset turn state safely (do not drop incoming customer speech)
            self.reset_turn(clear_audio_queue=False)

            # Immediate reconnect with new language parameter
            self._reconnect_count = 0
            if await self._connect_ws():
                send_task = asyncio.create_task(self._send_loop(), name=f"dg_send_{self.call_id}")
                recv_task = asyncio.create_task(self._recv_loop(), name=f"dg_recv_{self.call_id}")
                keepalive_task = asyncio.create_task(self._keepalive_loop(), name=f"dg_keepalive_{self.call_id}")
                self._tasks = [send_task, recv_task, keepalive_task]
                logger.info(f"[DEEPGRAM_LANG_SWITCH_SUCCESS] call_id={self.call_id} now streaming STT in language='{target_lang}'")
                logger.info(
                    f"\n[STT_LANGUAGE]"
                    f"\n  call_id={self.call_id}"
                    f"\n  provider=deepgram"
                    f"\n  model={self.model}"
                    f"\n  requested_language={target_lang}"
                    f"\n  actual_session_language_configuration={self.language}"
                    f"\n  reconnect_count={self._reconnect_count}"
                    f"\n  switch_success=True"
                )
                return True

            logger.error(f"[DEEPGRAM_LANG_SWITCH_FAIL] call_id={self.call_id} failed to connect with language='{target_lang}'")
            logger.info(
                f"\n[STT_LANGUAGE]"
                f"\n  call_id={self.call_id}"
                f"\n  provider=deepgram"
                f"\n  model={self.model}"
                f"\n  requested_language={target_lang}"
                f"\n  actual_session_language_configuration={self.language}"
                f"\n  reconnect_count={self._reconnect_count}"
                f"\n  switch_success=False"
            )
            return False

    async def start(self):
        """Establish Deepgram WebSocket streaming connection and launch background tasks."""
        if self._running:
            return

        self._running = True
        self._reconnect_count = 0

        if not await self._connect_ws():
            self._connected = False
            logger.warning(
                f"[STT_CONNECTION_STATUS] call_id={self.call_id} connected=False provider=fallback_local "
                f"reason='initial_connect_failed' — scheduling background Deepgram recovery"
            )
            if self.on_error:
                try:
                    res = self.on_error(self.call_id, Exception("Initial Deepgram connection failed"))
                    if asyncio.iscoroutine(res):
                        await res
                except Exception:
                    pass
            # Keep _running=True so fallback runs cleanly and Deepgram reconnects once DNS/network recovers
            reconnect_task = asyncio.create_task(self._reconnect(), name=f"dg_init_reconnect_{self.call_id}")
            self._tasks = [reconnect_task]
            return

        # Spawn concurrent non-blocking tasks for sending audio, keepalive & receiving transcripts
        send_task = asyncio.create_task(self._send_loop(), name=f"dg_send_{self.call_id}")
        recv_task = asyncio.create_task(self._recv_loop(), name=f"dg_recv_{self.call_id}")
        keepalive_task = asyncio.create_task(self._keepalive_loop(), name=f"dg_keepalive_{self.call_id}")
        self._tasks = [send_task, recv_task, keepalive_task]

    def feed_pcm16_audio(self, pcm16_bytes: bytes):
        """
        Feed raw PCM16 (Linear16 8000Hz mono) audio from RTP receiver.
        Never blocks the RTP receiver thread.
        """
        if not self._running or not pcm16_bytes:
            return
        try:
            self._audio_queue.put_nowait(pcm16_bytes)
        except asyncio.QueueFull:
            pass  # Drop oldest frame to preserve live real-time latency

    async def _keepalive_loop(self):
        """Send periodic Deepgram KeepAlive every 2s when no audio was sent in the last 3s to prevent code=1011 idle timeout."""
        while self._running and self._connected and self._ws:
            try:
                await asyncio.sleep(2.0)
                if not (self._running and self._connected and self._ws):
                    break
                if (time.monotonic() - getattr(self, "_last_audio_sent_time", 0.0)) >= 3.0:
                    await self._ws.send(json.dumps({"type": "KeepAlive"}))
                    logger.debug(f"[DEEPGRAM_KEEPALIVE_SENT] call_id={self.call_id}")
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self._running:
                    logger.debug(f"[DEEPGRAM_KEEPALIVE_WARN] call_id={self.call_id}: {exc}")
                break

    async def _send_loop(self):
        """Continuously streams raw PCM16 audio chunks to Deepgram over WebSocket."""
        last_audio_sent_time = time.monotonic()
        self._last_audio_sent_time = last_audio_sent_time
        chunks_sent = 0
        while self._running and self._connected and self._ws:
            try:
                try:
                    chunk = await asyncio.wait_for(self._audio_queue.get(), timeout=2.0)
                    if chunk and self._ws:
                        if not hasattr(self, "_audio_bytes_sent_in_utterance"):
                            self._audio_bytes_sent_in_utterance = 0
                        self._audio_bytes_sent_in_utterance += len(chunk)
                        await self._ws.send(chunk)
                        self._last_audio_sent_time = time.monotonic()
                        now_t = time.time()
                        chunks_sent += 1
                        if chunks_sent == 1 or chunks_sent % 50 == 0:
                            dur_ms = round((len(chunk) / (self.sample_rate * 2)) * 1000)
                            logger.info(
                                f"[DEEPGRAM_AUDIO] call_id={self.call_id} chunk_bytes={len(chunk)} "
                                f"sample_rate={self.sample_rate} channels=1 sample_width=2 "
                                f"encoding=linear16 audio_duration_ms={dur_ms}"
                            )
                            logger.info(
                                f"[STT_AUDIO_FRAME_SENT] call_id={self.call_id} chunk_bytes={len(chunk)} "
                                f"total_chunks={chunks_sent} total_bytes={self._audio_bytes_sent_in_utterance}"
                            )
                            logger.info(
                                f"[DEEPGRAM_AUDIO_BYTES_SENT] call_id={self.call_id} chunk_bytes={len(chunk)} "
                                f"total_bytes={self._audio_bytes_sent_in_utterance} chunks_sent={chunks_sent}"
                            )
                        logger.debug(
                            f"[DEEPGRAM_AUDIO_SENT] call_id={self.call_id} chunk_bytes={len(chunk)} timestamp={now_t:.4f}"
                        )
                        last_audio_sent_time = time.monotonic()
                except asyncio.TimeoutError:
                    if self._ws and (time.monotonic() - last_audio_sent_time) >= 3.0:
                        await self._ws.send(json.dumps({"type": "KeepAlive"}))
                        last_audio_sent_time = time.monotonic()

            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self._running:
                    logger.warning(f"[DEEPGRAM_SEND_WARN] call_id={self.call_id}: {exc}")
                break

        # _send_loop exited: only trigger reconnect if _recv_loop hasn't already
        # (checked via lock — if lock is already held, _recv_loop owns reconnect)
        if self._running and not self._connected and not (self._reconnect_lock is not None and self._reconnect_lock.locked()):
            asyncio.create_task(self._reconnect())

    async def _recv_loop(self):
        """Continuously receives real-time JSON transcription frames from Deepgram."""
        while self._running and self._connected and self._ws:
            try:
                msg = await self._ws.recv()
                if not msg:
                    continue

                data = json.loads(msg)
                msg_type = data.get("type")

                if msg_type == "Results":
                    await self._handle_results_message(data)
                elif msg_type == "UtteranceEnd":
                    await self._handle_utterance_end(data)
                elif msg_type == "Metadata":
                    pass
                elif msg_type == "Error":
                    err_msg = data.get("message") or data.get("description") or str(data)
                    logger.error(f"[DEEPGRAM_ERROR] call_id={self.call_id} error='{err_msg}' code=DG_API_ERROR")

            except asyncio.CancelledError:
                break
            except websockets.exceptions.ConnectionClosed as cc:
                if self._running:
                    logger.warning(
                        f"[DEEPGRAM_STREAM_CLOSED] call_id={self.call_id} code={cc.code} "
                        f"reason={cc.reason} — will attempt reconnect"
                    )
                    self._connected = False
                    # _recv_loop owns the primary reconnect trigger
                    asyncio.create_task(self._reconnect())
                break
            except Exception as exc:
                if self._running:
                    logger.error(f"[DEEPGRAM_RECV_ERROR] call_id={self.call_id}: {exc}")
                    self._connected = False
                    asyncio.create_task(self._reconnect())
                break

    async def _handle_results_message(self, data: Dict[str, Any]):
        """Handle Deepgram 'Results' message with interim or speech_final transcripts."""
        now = time.monotonic()
        channel = data.get("channel", {})
        alternatives = channel.get("alternatives", [])
        if not alternatives:
            return

        alt = alternatives[0]
        transcript = clean_transcript_text(alt.get("transcript") or "")
        confidence = alt.get("confidence", 0.0)
        self._last_detected_language = getattr(self, "language", "en") or "en"
        is_final = data.get("is_final", False)
        speech_final = data.get("speech_final", False)

        duration_s = data.get("duration", 0.0)
        if duration_s <= 0 and self._audio_bytes_sent_in_utterance > 0:
            duration_s = round(self._audio_bytes_sent_in_utterance / (self.sample_rate * 2), 2)

        # Word-level confidence calculation if alternative confidence is 0.0 or absent
        words = alt.get("words", [])
        if words and (confidence <= 0.0 or confidence is None):
            w_confs = [float(w.get("confidence")) for w in words if w.get("confidence") is not None]
            if w_confs:
                confidence = sum(w_confs) / len(w_confs)
        confidence = float(confidence or 0.0)
        if confidence > 0.0:
            self._last_turn_confidence = confidence

        # Cancel any active fallback debounce timer whenever ANY new speech arrives
        if transcript and self._debounce_task and not self._debounce_task.done():
            self._debounce_task.cancel()
            self._debounce_task = None

        # If previous turn was finalized or a final was recently accepted, check for trailing duplicate frame
        clean_curr = re.sub(r'[^\w\s\u0b80-\u0bff\u0900-\u097f\u0c80-\u0cff\u0c00-\u0c7f]', '', transcript).lower().strip() if transcript else ""
        recent_last = re.sub(r'[^\w\s\u0b80-\u0bff\u0900-\u097f\u0c80-\u0cff\u0c00-\u0c7f]', '', getattr(self, "_recent_final_text", "") or "").lower().strip()
        time_since_recent = now - getattr(self, "_recent_final_time", 0.0)
        if transcript and not getattr(self, "_current_partial_count", 0) and time_since_recent < 1.2 and clean_curr and recent_last and clean_curr == recent_last:
            if not speech_final and not is_final:
                logger.info(
                    f"[STT_LATE_PARTIAL_IGNORED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                    f"reason=adjacent_duplicate_after_final"
                )
            else:
                logger.info(
                    f"[STT_DUPLICATE_FINAL_IGNORED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                    f"reason=adjacent_duplicate_after_final"
                )
            logger.info(
                f"[STT_TURN_AGGREGATION] utterance_id={self._current_utt_id} "
                f"partial_count={getattr(self, '_current_partial_count', 0)} "
                f"final_transcript='{transcript}' duplicate_status=DUPLICATE_DROPPED accepted_status=REJECTED"
            )
            return

        if transcript and self._turn_finalized:
            clean_last = re.sub(r'[^\w\s\u0b80-\u0bff\u0900-\u097f\u0c80-\u0cff\u0c00-\u0c7f]', '', getattr(self, "_last_final_text", "") or "").lower().strip()
            time_since_final = now - getattr(self, "_last_final_time", 0.0)

            # Drop frame ONLY if it is an exact identical transcript arriving within 1.2s of finalization (trailing duplicate packet from Deepgram)
            if time_since_final < 1.2 and clean_curr and clean_last and clean_curr == clean_last:
                if not speech_final and not is_final:
                    logger.info(
                        f"[STT_LATE_PARTIAL_IGNORED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                        f"reason=trailing_duplicate_after_final"
                    )
                else:
                    logger.info(
                        f"[STT_DUPLICATE_FINAL_IGNORED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                        f"reason=trailing_duplicate_after_final"
                    )
                logger.info(
                    f"[STT_TURN_AGGREGATION] utterance_id={self._current_utt_id} "
                    f"partial_count={getattr(self, '_current_partial_count', 0)} "
                    f"final_transcript='{transcript}' duplicate_status=DUPLICATE_DROPPED accepted_status=REJECTED"
                )
                return

            if transcript == self._last_final_text and time_since_final < 0.8:
                if not speech_final and not is_final:
                    logger.info(
                        f"[STT_LATE_PARTIAL_IGNORED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                        f"reason=trailing_duplicate_after_final"
                    )
                else:
                    logger.info(
                        f"[STT_DUPLICATE_FINAL_IGNORED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                        f"reason=trailing_duplicate_after_final"
                    )
                logger.info(
                    f"[STT_TURN_AGGREGATION] utterance_id={self._current_utt_id} "
                    f"partial_count={getattr(self, '_current_partial_count', 0)} "
                    f"final_transcript='{transcript}' duplicate_status=DUPLICATE_DROPPED accepted_status=REJECTED"
                )
                return

            # Genuine new turn starting: unfinalize immediately
            self._turn_finalized = False
            self._accumulated_finals = []
            self._current_turn_transcript = ""
            self._last_partial_text = ""
            self._last_partial_time = 0.0
            self._current_partial_count = 0
            self._utterance_start_time = now
            self._first_partial_time = now
            self._audio_bytes_sent_in_utterance = 0

        if transcript:
            self._current_turn_transcript = transcript
            if self._utterance_start_time is None:
                self._utterance_start_time = now
                self._first_partial_time = now

        # ── Interim Transcript (CUSTOMER_PARTIAL) ───────────────────
        if not speech_final and not is_final:
            if self._utterance_states.get(self._current_utt_id) in ("FINAL_RECEIVED", "PROCESSED"):
                logger.info(
                    f"[STT_LATE_PARTIAL_IGNORED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                    f"reason=utterance_already_finalized"
                )
                return
            interim_full = " ".join([p for p in (self._accumulated_finals + [transcript]) if p]).strip()
            if interim_full and interim_full != self._last_partial_text:
                self._last_partial_text = interim_full
                self._last_partial_time = now
                self._current_partial_count = getattr(self, "_current_partial_count", 0) + 1
                self._set_utt_state(self._current_utt_id, "RECEIVING_PARTIAL")
                logger.info(
                    f"[STT_PARTIAL_UPDATED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                    f"partial_length={len(interim_full)} provisional_message_updated=True"
                )
                logger.info(
                    f"[DEEPGRAM_AUDIO_RECEIVED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                    f"duration_s={duration_s:.2f}"
                )
                logger.info(
                    f"[DEEPGRAM_AUDIO_TRANSCRIBED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                    f"text='{interim_full}' is_final=False speech_final=False"
                )
                logger.info(
                    f"[DEEPGRAM_PARTIAL] call_id={self.call_id} utterance_id={self._current_utt_id} "
                    f"text='{interim_full}' timestamp={time.time():.4f}"
                )
                logger.info(
                    f"[STT_INTERIM_TRANSCRIPT] call_id={self.call_id} utterance_id={self._current_utt_id} "
                    f"text='{interim_full}' detected_language={getattr(self, '_last_detected_language', '')}"
                )
                if self.on_partial:
                    try:
                        det = getattr(self, "_last_detected_language", "")
                        try:
                            res = self.on_partial(self._current_utt_id, interim_full, duration_s, det)
                        except TypeError:
                            res = self.on_partial(self._current_utt_id, interim_full, duration_s)
                        if asyncio.iscoroutine(res):
                            await res
                    except Exception as e:
                        logger.warning(f"[DG_PARTIAL_CALLBACK_ERR] {e}")

            # Safety fallback debounce timer (0.85s): fires ONLY if Deepgram VAD / UtteranceEnd hangs completely
            if interim_full:
                if self._debounce_task and not self._debounce_task.done():
                    self._debounce_task.cancel()

                target_utt = self._current_utt_id
                wait_s = 3.5
                async def _debounce_interim_finalize(txt: str, conf: float, dur: float, target_id: str, delay_s: float = wait_s):
                    try:
                        await asyncio.sleep(delay_s)
                        while not self._turn_finalized and self._running and self._current_utt_id == target_id:
                            quiet_s = time.monotonic() - getattr(self, "_last_partial_time", 0.0)
                            if quiet_s >= 1.2:
                                break
                            await asyncio.sleep(max(0.1, 1.2 - quiet_s))
                        if not self._turn_finalized and self._running and self._current_utt_id == target_id:
                            logger.info(f"[DEEPGRAM_ENDPOINT] Long interim fallback finalized: '{txt}' utt_id={target_id}")
                            self._speech_endpoint_time = time.monotonic()
                            await self._finalize_utterance(txt, conf, dur)
                    except asyncio.CancelledError:
                        pass

                self._debounce_task = asyncio.create_task(_debounce_interim_finalize(interim_full, confidence, duration_s, target_utt))
            return

        # ── Middle is_final chunk (confirmed words of ongoing utterance) ──
        if is_final and not speech_final:
            accum_prior = " ".join(self._accumulated_finals).strip()
            if transcript:
                if accum_prior and transcript.lower().startswith(accum_prior.lower()):
                    self._accumulated_finals = [transcript]
                elif not self._accumulated_finals or transcript != self._accumulated_finals[-1]:
                    self._accumulated_finals.append(transcript)
            accumulated_text = " ".join(self._accumulated_finals).strip() or transcript

            if accumulated_text:
                if self._utterance_states.get(self._current_utt_id) in ("FINAL_RECEIVED", "PROCESSED"):
                    logger.info(
                        f"[STT_LATE_PARTIAL_IGNORED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                        f"reason=utterance_already_finalized"
                    )
                    return
                if accumulated_text != self._last_partial_text:
                    self._last_partial_text = accumulated_text
                    self._current_partial_count = getattr(self, "_current_partial_count", 0) + 1
                    self._set_utt_state(self._current_utt_id, "RECEIVING_PARTIAL")
                    logger.info(
                        f"[STT_PARTIAL_UPDATED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                        f"partial_length={len(accumulated_text)} provisional_message_updated=True"
                    )
                    logger.info(
                        f"[DEEPGRAM_AUDIO_RECEIVED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                        f"duration_s={duration_s:.2f}"
                    )
                    logger.info(
                        f"[DEEPGRAM_AUDIO_TRANSCRIBED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                        f"text='{accumulated_text}' is_final=True speech_final=False"
                    )
                    logger.info(
                        f"[DEEPGRAM_PARTIAL] call_id={self.call_id} utterance_id={self._current_utt_id} "
                        f"text='{accumulated_text}' timestamp={time.time():.4f}"
                    )
                    logger.info(
                        f"[STT_INTERIM_TRANSCRIPT] call_id={self.call_id} utterance_id={self._current_utt_id} "
                        f"text='{accumulated_text}' detected_language={getattr(self, '_last_detected_language', '')}"
                    )
                    if self.on_partial:
                        try:
                            res = self.on_partial(self._current_utt_id, accumulated_text, duration_s)
                            if asyncio.iscoroutine(res):
                                await res
                        except Exception as e:
                            logger.warning(f"[DG_PARTIAL_CALLBACK_ERR] {e}")

                # Safety fallback debounce timer (0.55s) in case speech_final is delayed by line noise
                if self._debounce_task and not self._debounce_task.done():
                    self._debounce_task.cancel()

                target_utt = self._current_utt_id
                if self._is_incomplete_trailing_clause(accumulated_text):
                    wait_final_s = 1.2
                elif self._is_complete_conversational_question(accumulated_text) or accumulated_text.rstrip().endswith((".", "?", "!")):
                    wait_final_s = 0.35
                else:
                    wait_final_s = 0.55
                async def _debounce_finalize(txt: str, conf: float, dur: float, target_id: str, delay_s: float = wait_final_s):
                    try:
                        await asyncio.sleep(delay_s)
                        if not self._turn_finalized and self._running and self._current_utt_id == target_id:
                            logger.info(f"[DEEPGRAM_ENDPOINT] Final chunk debounce finalized: '{txt}' utt_id={target_id}")
                            self._speech_endpoint_time = time.monotonic()
                            await self._finalize_utterance(txt, conf, dur)
                    except asyncio.CancelledError:
                        pass

                self._debounce_task = asyncio.create_task(_debounce_finalize(accumulated_text, confidence, duration_s, target_utt))
            return

        # ── speech_final: true (Deepgram Natural Endpoint Reached) ───
        if speech_final:
            self._speech_endpoint_time = time.monotonic()
            if self._debounce_task and not self._debounce_task.done():
                self._debounce_task.cancel()
                self._debounce_task = None

            if self._turn_finalized:
                # Already finalized by debounce timer or previous frame for this utterance!
                return

            accum_prior = " ".join(self._accumulated_finals).strip()
            if transcript:
                if accum_prior and transcript.lower().startswith(accum_prior.lower()):
                    self._accumulated_finals = [transcript]
                elif not self._accumulated_finals or transcript != self._accumulated_finals[-1]:
                    self._accumulated_finals.append(transcript)
            final_text = " ".join(self._accumulated_finals).strip() or transcript or getattr(self, "_last_partial_text", "").strip()
            if accum_prior and transcript and final_text != accum_prior:
                logger.info(
                    f"[STT_CONTINUATION_RECEIVED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                    f"text='{final_text}'"
                )
                logger.info(
                    f"[STT_CONTINUATION_MERGED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                    f"prior_text='{accum_prior}' continuation_text='{transcript}' merged_text='{final_text}'"
                )

            if not final_text:
                # Pure silence endpoint without any prior speech in this turn
                self._first_partial_time = None
                self._utterance_start_time = None
                self._audio_bytes_sent_in_utterance = 0
                self._current_turn_transcript = ""
                self._accumulated_finals = []
                self._last_partial_text = ""
                self._last_partial_time = 0.0
                return

            if self._is_complete_conversational_question(final_text):
                logger.info(
                    f"[STT_VALID_QUESTION_ACCEPTED] call_id={self.call_id} utterance_id={self._current_utt_id} "
                    f"text='{final_text}' reason=complete_conversational_question"
                )

            # Hold dangling incomplete fragments once so immediate caller continuation stays on the same utterance
            if self._is_incomplete_trailing_clause(final_text) and getattr(self, "_incomplete_hold_count", 0) < 1:
                self._incomplete_hold_count = getattr(self, "_incomplete_hold_count", 0) + 1
                self._accumulated_finals = [final_text]
                self._last_partial_text = final_text
                self._set_utt_state(self._current_utt_id, "RECEIVING_PARTIAL")
                hold_ms = max(300, min(1500, int(getattr(settings, "STT_INCOMPLETE_HOLD_MS", 850) or 850)))
                logger.info(
                    f"[STT_FRAGMENT_HELD] call_id={self.call_id} utterance_id={self._current_utt_id} "
                    f"text='{final_text}' hold_ms={hold_ms} reason=incomplete_trailing_clause"
                )
                logger.info(
                    f"[STT_INCOMPLETE_FRAGMENT_HELD] call_id={self.call_id} utterance_id={self._current_utt_id} "
                    f"text='{final_text}' reason=incomplete_trailing_clause"
                )
                if self.on_partial:
                    try:
                        res = self.on_partial(self._current_utt_id, final_text, duration_s)
                        if asyncio.iscoroutine(res):
                            await res
                    except Exception:
                        pass

                target_utt = self._current_utt_id
                async def _debounce_incomplete_hold(txt: str, conf: float, dur: float, target_id: str, h_ms: int):
                    try:
                        await asyncio.sleep(h_ms / 1000.0)
                        if not self._turn_finalized and self._running and self._current_utt_id == target_id:
                            if len(txt.split()) <= 1 and self._is_non_meaningful_fragment(txt, conf, dur):
                                logger.info(
                                    f"[STT_INCOMPLETE_FRAGMENT_HELD] call_id={self.call_id} utterance_id={target_id} "
                                    f"text='{txt}' action=DISCARDED_NO_CONTINUATION"
                                )
                                self.reset_turn(clear_audio_queue=False)
                            else:
                                logger.info(
                                    f"[STT_HOLD_TIMEOUT_RELEASED] call_id={self.call_id} utterance_id={target_id} "
                                    f"hold_duration_ms={h_ms} release_reason=hold_timeout_no_continuation"
                                )
                                await self._finalize_utterance(txt, conf, dur)
                    except asyncio.CancelledError:
                        pass

                coro = _debounce_incomplete_hold(final_text, confidence, duration_s, target_utt, hold_ms)
                try:
                    self._debounce_task = asyncio.create_task(coro)
                except RuntimeError:
                    coro.close()
                return

            await self._finalize_utterance(final_text, confidence, duration_s)

    async def _finalize_utterance(self, transcript: str, confidence: float, duration_s: float):
        """Emit CUSTOMER_FINAL, trigger conversational AI, and reset utterance state cleanly."""
        try:
            _curr_task = asyncio.current_task()
        except RuntimeError:
            _curr_task = None
        if self._debounce_task and not self._debounce_task.done() and self._debounce_task is not _curr_task:
            self._debounce_task.cancel()
        self._debounce_task = None

        now = time.monotonic()
        text = clean_transcript_text(transcript)
        if not text or self._turn_finalized:
            return

        utt_id = self._current_utt_id
        partial_cnt = getattr(self, "_current_partial_count", 0)
        if utt_id in self._processed_final_utt_ids or self._utterance_states.get(utt_id) in ("FINAL_RECEIVED", "PROCESSED"):
            logger.info(
                f"[STT_DUPLICATE_FINAL_IGNORED] call_id={self.call_id} utterance_id={utt_id} "
                f"reason=utterance_already_finalized"
            )
            logger.info(
                f"[STT_TURN_AGGREGATION] utterance_id={utt_id} partial_count={partial_cnt} "
                f"final_transcript='{text}' duplicate_status=DUPLICATE_UTT_ID accepted_status=REJECTED"
            )
            return
        self._set_utt_state(utt_id, "FINAL_RECEIVED")
        self._processed_final_utt_ids.add(utt_id)
        logger.info(
            f"[STT_FINAL_ACCEPTED] call_id={self.call_id} utterance_id={utt_id} "
            f"final_transcript='{text}' accepted=true"
        )
        logger.info(
            f"[STT_TURN_AGGREGATION] utterance_id={utt_id} partial_count={partial_cnt} "
            f"final_transcript='{text}' duplicate_status=NONE accepted_status=ACCEPTED"
        )

        # Mark finalized for this turn
        self._turn_finalized = True
        self._last_final_text = text
        self._last_final_time = now
        self._recent_final_text = text
        self._recent_final_time = now

        # Immediately advance utterance counter for next turn so no trailing frame can reuse this utt_id
        self._utterance_counter += 1
        self._current_utt_id = f"utt_{self._utterance_counter}"

        t_start = self._utterance_start_time or (now - max(0.5, duration_s))
        t_first_partial = self._first_partial_time or t_start
        t_speech_endpoint = getattr(self, "_speech_endpoint_time", None) or now
        self._speech_endpoint_time = None
        if t_speech_endpoint < t_start or (now - t_speech_endpoint) > 4.0:
            t_speech_endpoint = now - 0.25

        first_partial_ms = max(40, round((t_first_partial - t_start) * 1000))
        final_ms = max(80, round((now - t_start) * 1000))

        actual_dur_s = duration_s if duration_s > 0.1 else round(final_ms / 1000.0, 2)
        customer_speech_duration_ms = round(actual_dur_s * 1000)
        finalization_latency_ms = max(40, round((now - t_speech_endpoint) * 1000))
        real_conf = float(confidence if (confidence is not None and confidence > 0.0) else getattr(self, "_last_turn_confidence", 1.0) or 1.0)

        logger.info(
            f"[DEEPGRAM_AUDIO_RECEIVED] call_id={self.call_id} utterance_id={utt_id} "
            f"duration_s={actual_dur_s:.2f}"
        )
        logger.info(
            f"[DEEPGRAM_AUDIO_TRANSCRIBED] call_id={self.call_id} utterance_id={utt_id} "
            f"text='{text}' is_final=True speech_final=True"
        )
        logger.info(
            f"[DEEPGRAM_FINAL] call_id={self.call_id} utterance_id={utt_id} "
            f"text='{text}' speech_dur={customer_speech_duration_ms}ms "
            f"finalization={finalization_latency_ms}ms timestamp={time.time():.4f}"
        )
        logger.info(
            f"[STT_FINAL_TRANSCRIPT] call_id={self.call_id} utterance_id={utt_id} "
            f"text='{text}' confidence={real_conf:.2f} detected_language={getattr(self, '_last_detected_language', '')}"
        )
        logger.info(
            f"[LANGUAGE_DETECTION] call_id={self.call_id} utterance_id={utt_id} "
            f"text='{text}' detected_language={getattr(self, '_last_detected_language', '')}"
        )

        saved_partial = str(getattr(self, "_last_partial_text", "") or "").strip()
        if text.startswith("@") and saved_partial and "@" in saved_partial:
            logger.info(f"[DEEPGRAM_PARTIAL_VS_FINAL] Discrepancy observed: final='{text}' partial='{saved_partial}'")

        metrics = {
            "call_id": self.call_id,
            "utt_id": utt_id,
            "text": text,
            "partial_transcript": saved_partial,
            "confidence": real_conf,
            "audio_duration_s": actual_dur_s,
            "audio_duration_ms": customer_speech_duration_ms,
            "customer_speech_duration_ms": customer_speech_duration_ms,
            "finalization_latency_ms": finalization_latency_ms,
            "stt_finalization_ms": finalization_latency_ms,
            "audio_bytes": self._audio_bytes_sent_in_utterance,
            "deepgram_first_partial_ms": first_partial_ms,
            "deepgram_final_ms": final_ms,
            "total_turnaround_ms": final_ms,
            "first_partial_ms": first_partial_ms,
            "final_transcript_ms": final_ms,
            "stt_latency_ms": final_ms,
            "detected_language": getattr(self, "_last_detected_language", ""),
            "t_audio_rx": t_start,
            "t_stt_partial": t_first_partial,
            "t_speech_endpoint": t_speech_endpoint,
            "t_stt_final": now,
            "speech_end_monotonic": t_speech_endpoint,
            "timestamp": time.time(),
        }

        logger.info(
            f"\n[STT_LATENCY]"
            f"\n  call_id={self.call_id}"
            f"\n  utterance_id={utt_id}"
            f"\n  audio_duration={actual_dur_s:.2f}s ({customer_speech_duration_ms}ms)"
            f"\n  customer_speech_duration_ms={customer_speech_duration_ms}ms"
            f"\n  finalization_latency_ms={finalization_latency_ms}ms"
            f"\n  total_turnaround_ms={final_ms}ms"
            f"\n  first_partial_ms={first_partial_ms}ms"
            f"\n  final_ms={final_ms}ms"
            f"\n  confidence={real_conf:.2f}"
            f"\n  text='{text}'"
        )

        # Reset buffers for next turn
        self._first_partial_time = None
        self._utterance_start_time = None
        self._audio_bytes_sent_in_utterance = 0
        self._current_turn_transcript = ""
        self._accumulated_finals = []
        self._last_partial_text = ""
        self._last_partial_time = 0.0
        self._current_partial_count = 0
        self._incomplete_hold_count = 0

        # Dispatch final transcript to conversational decision engine exactly once
        if self.on_final:
            try:
                res = self.on_final(utt_id, text, metrics)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as e:
                logger.error(f"[DG_FINAL_CALLBACK_ERR] call_id={self.call_id} utt_id={utt_id} text='{text}': {e}", exc_info=True)
            finally:
                self._set_utt_state(utt_id, "PROCESSED")

    async def _handle_utterance_end(self, data: Dict[str, Any]):
        """Deepgram indicates customer finished speaking turn."""
        self._speech_endpoint_time = time.monotonic()
        if self._debounce_task and not self._debounce_task.done():
            self._debounce_task.cancel()
            self._debounce_task = None

        if self._turn_finalized:
            return

        final_candidates = self._accumulated_finals or (
            [getattr(self, "_last_partial_text", "").strip()] if getattr(self, "_last_partial_text", "").strip()
            else ([self._current_turn_transcript.strip()] if getattr(self, "_current_turn_transcript", "").strip() else [])
        )
        text = " ".join(final_candidates).strip()
        self._current_turn_transcript = ""
        self._accumulated_finals = []
        if text:
            clean_curr = re.sub(r'[^\w\s\u0b80-\u0bff\u0900-\u097f\u0c80-\u0cff\u0c00-\u0c7f]', '', text).lower().strip()
            clean_last = re.sub(r'[^\w\s\u0b80-\u0bff\u0900-\u097f\u0c80-\u0cff\u0c00-\u0c7f]', '', getattr(self, "_last_final_text", "") or "").lower().strip()
            time_since_final = time.monotonic() - getattr(self, "_last_final_time", 0.0)
            if time_since_final < 0.5 and clean_curr and clean_last and clean_curr == clean_last:
                logger.debug(f"[DEEPGRAM_DUP_UTT_END] Trailing utterance_end for finalized turn ignored: '{text}'")
                return
            dur = round(self._audio_bytes_sent_in_utterance / (self.sample_rate * 2), 2) if self._audio_bytes_sent_in_utterance > 0 else 0.5
            end_conf = float(getattr(self, "_last_turn_confidence", 1.0) or 1.0)
            await self._finalize_utterance(text, end_conf, dur)
            return

        self._first_partial_time = None
        self._utterance_start_time = None
        self._audio_bytes_sent_in_utterance = 0
        self._current_turn_transcript = ""
        self._last_partial_text = ""
        self._last_partial_time = 0.0

    async def stop(self):
        """Cleanly close WebSocket connection and release streaming resources."""
        if not self._running:
            return
        self._running = False
        self._connected = False

        debounce = getattr(self, "_debounce_task", None)
        if debounce and not debounce.done():
            debounce.cancel()
            if hasattr(debounce, "__await__"):
                try:
                    await debounce
                except (asyncio.CancelledError, Exception):
                    pass
        self._debounce_task = None

        try:
            if self._ws:
                await self._ws.send(json.dumps({"type": "CloseStream"}))
                await asyncio.sleep(0.05)
                await self._ws.close()
        except Exception:
            pass
        finally:
            self._ws = None

        try:
            current = asyncio.current_task()
        except RuntimeError:
            current = None
        pending_tasks = [t for t in list(self._tasks) if t is not current and not t.done()]
        for task in pending_tasks:
            task.cancel()

        if pending_tasks:
            try:
                await asyncio.wait(pending_tasks, timeout=0.5)
            except Exception:
                pass
        self._tasks.clear()

        # Drain audio queue and clear bounded utterance states on call completion
        self._utterance_states.clear()
        self._processed_final_utt_ids.clear()
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except Exception:
                break

        logger.info(f"[DEEPGRAM_TASK_CLEANUP] call_id={self.call_id} cleaned_tasks={len(pending_tasks)}")
        logger.info(f"[DEEPGRAM_STREAM_STOPPED] call_id={self.call_id}")
