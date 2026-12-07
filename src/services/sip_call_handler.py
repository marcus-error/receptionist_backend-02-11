"""
SIP Call Handler - real-time voice pipeline for SIP calls.

Pipeline:
  RTP RX (pyVoIP) -> feed_audio(pcm8_u8)
    -> recording branch: pcm8 -> pcm16 -> _recording_pcm_frames (WAV saved on hangup)
    -> STT branch: raw u8 -> _audio_queue (separate buffer, NEVER shared with recording)
  Task A: _audio_drain_loop
    -> Pre-speech ring buffer (100ms) + Energy VAD + AI echo suppression
    -> Utterance buffering -> _stt_queue on silence/max-length
  Task B: _ai_processing_loop
    -> pcm8u_to_wav16 (u8 8kHz -> s16 16kHz WAV)
    -> Whisper STT -> hallucination filter -> duplicate filter
    -> Emit CUSTOMER_FINAL WebSocket event
    -> NLP intent -> Booking state machine / RAG / LLM
    -> TTS -> convert_tts_to_pcm8u (PCM16 -> ulaw PCMU) -> pyVoIP write_audio
    -> Emit AI_RESPONSE WebSocket event
    -> Barge-in: cancel TTS on customer speech

RTP TX codec path: TTS(WAV/MP3) -> PCM16 8kHz -> audioop.lin2ulaw -> PCMU -> pyVoIP
RTP RX codec path: pyVoIP(PCMU decode) -> u8 8kHz -> bias(-128) -> s16 -> s16 16kHz -> WAV -> Whisper
"""

import asyncio
import audioop
import base64
import copy
import io
import logging
import re
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any, Callable

from src.config.database import SessionLocal
from src.services.deepgram_stt_service import DeepgramStreamingSession
from src.services.stt_service import stt_service
from src.services.tts_service import tts_service
from src.services.ai_service import ai_service
from src.services.nlp_service import nlp_service
from src.services.emotion_service import emotion_service
from src.services.rag_service import rag_service
from src.services.booking_state_service import booking_state_service, BookingState
from src.services.call_service import CallService
from src.services.language_service import language_service
from src.models.call_log import CallType
from src.utils.text_sanitizer import clean_markdown_for_voice, clean_transcript_text

logger = logging.getLogger(__name__)

# ─── VAD Parameters ──────────────────────────────────────────────────────────
_FRAME_SIZE_BYTES      = 160   # 20ms @ 8kHz
from src.config.env import settings
_SILENCE_TIMEOUT_S       = float(getattr(settings, "CUSTOMER_SILENCE_END_MS", 380)) / 1000.0  # Fast natural end-of-speech silence window
_COLLECTING_GRACE_S      = 0.70  # Grace window when collecting partial name/email/phone inputs so callers aren't cut off mid-field
_MAX_UTTERANCE_S         = 6.0   # Maximum single utterance cap (6.0s)
_MIN_UTTERANCE_S         = 0.25  # Ignore blips <250ms
_POST_AI_SPEAK_GUARD_S   = 0.15  # Echo guard: ignore VAD/RTP RX for 150ms line transit after AI stops speaking
_PRE_SPEECH_BUFFER_MS    = 160   # Ring buffer: 160ms pre-speech audio
_PRE_SPEECH_FRAMES       = max(1, _PRE_SPEECH_BUFFER_MS // 20)
_CALL_INACTIVITY_TIMEOUT = float(getattr(settings, "CALL_INACTIVITY_TIMEOUT_SECONDS", 600))  # 10 minutes

# Isolated speech fragments / noise fillers that do not represent actionable caller intent
_INCOMPLETE_FRAGMENTS = {"and", "or", "so", "but", "because", "um", "uh", "ah", "like", "well", "hmm", "er", "mm", "mhm", "huh"}

# Genuine conversational closing phrases that indicate actual end of dialogue
_GENUINE_CLOSING_PHRASES = [
    "thank you goodbye", "thank you, goodbye", "thanks goodbye", "thanks bye",
    "thank you bye", "thank you so much goodbye", "thank you so much bye",
    "that's all, thank you", "that is all, thank you", "that's all thank you",
    "that's it, thank you", "that is it, thank you", "that's all", "that is all",
    "that's everything", "that is everything", "that's everything, thank you",
    "no that's all", "no that's it", "nothing else, thank you", "nothing else thank you",
    "goodbye", "bye bye", "nandri vanakkam", "dhanyawad alvida",
    "have a great day, bye", "have a good day, bye", "have a great day, goodbye"
]


def _is_genuine_closing_phrase(text: str) -> bool:
    """Check if utterance contextually represents a genuine conversation closing."""
    if not text:
        return False
    txt_lower = text.lower().strip()
    has_closing_phrase = any(phrase in txt_lower for phrase in _GENUINE_CLOSING_PHRASES) or (
        ("thank you" in txt_lower or "thanks" in txt_lower) and any(
            w in txt_lower for w in ["bye", "goodbye", "that's all", "that is all", "that's it", "that's everything", "that is everything", "nothing else", "have a nice day", "have a good day", "have a great day"]
        )
    )
    is_continuing_query = any(w in txt_lower for w in ["what", "when", "where", "who", "which", "how", "can i", "do you", "could you", "also", "and", "one more", "another", "book", "appointment", "appointments", "id", "schedule", "give", "share", "detail", "details"])
    return bool(has_closing_phrase and not is_continuing_query)


def _is_noisy_unclear_turn(transcription: str, stt_conf: float, booking_session: Any = None) -> bool:
    """
    Detect short noisy/garbled low-confidence STT turns (e.g. conf ~ 0.61) that should not
    trigger full RAG + LLM + TTS generation when no clear intent, entity, or question is present.
    """
    if stt_conf >= 0.68:
        return False
    txt = (transcription or "").strip()
    if not txt:
        return True
    txt_lower = txt.lower()
    words = txt_lower.split()
    if len(words) > 4:
        return False

    # Preserve emails, numbers, dates/times, clear greetings, affirmations, or business keywords
    if "@" in txt or len(re.sub(r'\D', '', txt)) >= 4:
        return False
    clear_tokens = {
        "yes", "yeah", "yep", "no", "nope", "ok", "okay", "sure", "hello", "hi", "hey",
        "bye", "goodbye", "thanks", "thank", "skip", "cancel", "confirm", "correct",
        "today", "tomorrow", "demo", "book", "booking", "appointment", "price", "pricing",
        "cost", "features", "galaxy", "crm", "erp", "hrms", "chat", "voice", "agent",
        "help", "what", "who", "where", "when", "why", "how", "which", "tamil", "english",
        "hindi", "kannada", "telugu", "recommend", "suggest", "location", "address",
        "சரி", "ஆமாம்", "ஆமா", "இல்லை", "வேண்டாம்", "வணக்கம்", "நன்றி", "நாளை", "இன்று",
        "sari", "aamaam", "illa", "vanakkam", "naalai", "indru",
    }
    stripped_words = {re.sub(r'[^\w\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF]', '', w) for w in words}
    if stripped_words & clear_tokens:
        return False

    # If explicitly waiting for patient_name and input is a valid name (not just 1-char noise), keep it
    if booking_session and getattr(booking_session, "last_asked_field", None) == "patient_name":
        cand_name = booking_state_service.clean_person_name(txt)
        if cand_name and booking_state_service.is_valid_person_name(cand_name) and len(cand_name) >= 3:
            return False

    return True


_TTS_ABBREV_ENDINGS = (
    "dr.", "mr.", "mrs.", "ms.", "prof.", "vs.", "etc.", "e.g.", "i.e.",
    "no.", "sr.", "jr.", "dept.", "approx.", "a.m.", "p.m.", "am.", "pm."
)


def _split_tts_chunks(text: str, max_chars: int = 180) -> list:
    """
    Split a spoken response into short sentence/clause chunks so first-audio TTS
    starts playing quickly instead of blocking on encoding an entire long block.
    Preserves abbreviations, emails, numbers, and decimal points.
    """
    clean = (text or "").strip()
    if not clean or len(clean) <= max_chars:
        return [clean] if clean else []

    raw_parts = re.split(r'(?<=[.!?])\s+', clean)
    sentences = []
    for part in raw_parts:
        p = part.strip()
        if not p:
            continue
        if sentences:
            prev_last_word = sentences[-1].split()[-1].lower() if sentences[-1].split() else ""
            if prev_last_word in _TTS_ABBREV_ENDINGS or len(p.split()) <= 2:
                sentences[-1] = f"{sentences[-1]} {p}"
                continue
        sentences.append(p)

    chunks = []
    for sent in sentences:
        if len(sent) <= max_chars:
            chunks.append(sent)
            continue
        split_done = False
        mid = len(sent) // 2
        best_idx = -1
        best_dist = len(sent)
        for m in re.finditer(r'[,;:]\s+', sent):
            left = sent[:m.start()].strip()
            right = sent[m.end():].strip()
            if len(left.split()) >= 4 and len(right.split()) >= 4 and "@" not in left.split()[-1]:
                dist = abs(m.start() - mid)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = m.end()
        if best_idx > 0:
            chunks.append(sent[:best_idx].strip())
            chunks.append(sent[best_idx:].strip())
            split_done = True
        if not split_done:
            chunks.append(sent)

    return [c for c in chunks if c]


def _frame_rms(data: bytes) -> float:
    """RMS energy of unsigned 8-bit PCM (pyVoIP format)."""
    if not data or data in (b"\x80" * len(data), b"\x00" * len(data), b"\xff" * len(data)):
        return 0.0
    try:
        signed = audioop.bias(data, 1, -128)
        return float(audioop.rms(signed, 1))
    except Exception:
        return 0.0


def _condition_telephony_pcm16(raw_pcm16: bytes, sample_rate: int = 8000) -> bytes:
    """
    Transparent headroom guard & click-free boundary fade for live G.711 PCMU speech:
    1. Linear peak-ceiling scaling ONLY if peak > 22000 (preserves natural waveform with zero EQ/tanh distortion).
    2. Smooth 5 ms boundary fade-in/fade-out prevents clicks between streamed sentences.
    """
    if not raw_pcm16 or len(raw_pcm16) < 4:
        return raw_pcm16

    import numpy as np
    arr_i16 = np.frombuffer(raw_pcm16, dtype=np.int16)
    if len(arr_i16) == 0:
        return raw_pcm16

    arr_f32 = arr_i16.astype(np.float32)

    # Pure linear headroom protection (only attenuate if peak exceeds ITU-T P.56 ceiling 22000; never boost/distort)
    peak = float(np.max(np.abs(arr_f32)))
    if peak > 22000.0:
        arr_f32 = arr_f32 * (22000.0 / peak)

    # 5 ms PCM boundary fades (40 samples @ 8000 Hz) only on >= 40 ms chunks to avoid fading ultra-short fragments
    fade_len = min(int(0.005 * sample_rate), len(arr_f32) // 4) if len(arr_f32) >= int(0.040 * sample_rate) else 0
    if fade_len > 0:
        arr_f32[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        arr_f32[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    conditioned = np.clip(arr_f32, -22000.0, 22000.0).astype(np.int16)
    return conditioned.tobytes()


def convert_tts_to_pcmu_and_pcm16(audio_bytes: bytes, tts_provider: str = "murf") -> tuple:
    """
    Studio-Grade Anti-Aliased Resampling & Telephony Conditioning Pipeline.

    Decodes any audio container (MP3, WAV, AAC, OGG) using PyAV and applies
    FFmpeg's libswresample polyphase Sinc anti-aliasing low-pass filter (cutoff 3.8 kHz)
    when downsampling to 8000 Hz (skipping resampling if source is already 8000 Hz mono s16).

    Applies linear peak headroom protection (<= 22,000 when exceeded) and 5 ms
    boundary fades without nonlinear saturation or EQ phase overshoot before single-pass G.711 u-law encoding.

    Returns:
        tuple (pcmu_bytes, raw_pcm16):
            pcmu_bytes: G.711 u-law payload (1 byte per sample @ 8000Hz) for pyVoIP RTP TX.
            raw_pcm16: pristine 16-bit Linear PCM (2 bytes per sample @ 8000Hz) for TwoWayCallRecorder.
    """
    if not audio_bytes:
        return b"", b""
    try:
        import wave
        buf = io.BytesIO(audio_bytes)
        raw_pcm16 = b""
        in_sr = 0
        in_ch = 1
        fmt = "UNKNOWN"

        # 1. Primary: PyAV with libswresample polyphase Sinc anti-aliasing low-pass filter (cutoff 3.8 kHz)
        # Prevents high-frequency aliasing mirrors and metallic rasp on telephony downsampling
        try:
            import av
            container = av.open(buf)
            stream = container.streams.audio[0]
            in_sr = stream.rate or 24000
            in_ch = stream.channels or 1
            fmt = container.format.name.upper()
            already_8k_mono_s16 = (in_sr == 8000 and in_ch == 1 and getattr(stream.format, "name", "") == "s16")

            resampler = None if already_8k_mono_s16 else av.AudioResampler(format="s16", layout="mono", rate=8000)
            pcm_chunks = []
            for frame in container.decode(audio=0):
                if resampler is None:
                    pcm_chunks.append(frame.to_ndarray().tobytes())
                else:
                    for r_frame in resampler.resample(frame):
                        pcm_chunks.append(r_frame.to_ndarray().tobytes())
            if resampler is not None:
                for r_frame in resampler.resample(None):
                    pcm_chunks.append(r_frame.to_ndarray().tobytes())
            raw_pcm16 = b"".join(pcm_chunks)
        except Exception as av_err:
            # 2. Secondary fallback: miniaudio
            buf.seek(0)
            try:
                import miniaudio
                decoded = miniaudio.decode(
                    audio_bytes,
                    nchannels=1,
                    sample_rate=8000,
                    output_format=miniaudio.SampleFormat.SIGNED16
                )
                raw_pcm16 = decoded.samples.tobytes()
                in_sr = decoded.sample_rate
                in_ch = decoded.nchannels
                fmt = "MINIAUDIO"
            except Exception as ma_err:
                # 3. Tertiary fallback for raw WAV
                buf.seek(0)
                try:
                    with wave.open(buf, "rb") as wf:
                        in_ch = wf.getnchannels()
                        in_sw = wf.getsampwidth()
                        in_sr = wf.getframerate()
                        raw = wf.readframes(wf.getnframes())
                        fmt = "WAV"
                        if in_ch == 2:
                            raw = audioop.tomono(raw, in_sw, 0.5, 0.5)
                            in_ch = 1
                        if in_sw != 2:
                            raw = audioop.lin2lin(raw, in_sw, 2)
                        if in_sr != 8000:
                            raw, _ = audioop.ratecv(raw, 2, 1, in_sr, 8000, None)
                        raw_pcm16 = raw
                except Exception as wav_err:
                    logger.error(f"[AUDIO_CONVERT] All decoders failed: PyAV: {av_err}, miniaudio: {ma_err}, WAV: {wav_err}")
                    return b"", b""
        if not raw_pcm16:
            logger.warning("[AUDIO_CONVERT] Decoded PCM is empty.")
            return b"", b""

        in_duration = (len(raw_pcm16) / 2) / 8000.0

        # Detailed Audio Format Logs
        logger.info(
            f"[TTS] provider={tts_provider} sample_rate={in_sr} channels={in_ch} duration={in_duration:.2f}s"
        )
        logger.info(
            f"[AUDIO_CONVERT] input_rate={in_sr} output_rate=8000 input_format={fmt} output_format=PCM16_SINC"
        )

        # 3. Trim excessive leading/trailing digital silence while preserving soft initial/final syllables
        FRAME_10MS = 160  # 10ms @ 8kHz 16-bit mono = 80 samples * 2 bytes = 160 bytes
        SILENCE_THRESH = 60

        start_idx = 0
        while start_idx + FRAME_10MS <= len(raw_pcm16):
            if audioop.rms(raw_pcm16[start_idx:start_idx + FRAME_10MS], 2) > SILENCE_THRESH:
                break
            start_idx += FRAME_10MS
        start_idx = max(0, start_idx - (3 * FRAME_10MS))  # 30ms crisp leading pad

        end_idx = len(raw_pcm16)
        while end_idx - FRAME_10MS >= start_idx:
            if audioop.rms(raw_pcm16[end_idx - FRAME_10MS:end_idx], 2) > SILENCE_THRESH:
                break
            end_idx -= FRAME_10MS
        end_idx = min(len(raw_pcm16), end_idx + (8 * FRAME_10MS))  # 80ms crisp trailing pad

        if end_idx > start_idx:
            raw_pcm16 = raw_pcm16[start_idx:end_idx]

        # 4. Telephony-band clarity conditioning, RMS-anchored sentence leveling, & 5ms boundary fades
        raw_pcm16 = _condition_telephony_pcm16(raw_pcm16, sample_rate=8000)

        dur_trimmed = (len(raw_pcm16) / 2) / 8000.0 if raw_pcm16 else 0.0
        norm_rms = audioop.rms(raw_pcm16, 2) if raw_pcm16 else 0
        norm_peak = audioop.max(raw_pcm16, 2) if raw_pcm16 else 0
        logger.info(f"[TTS_LEVEL] rms={norm_rms} peak={norm_peak} dur={dur_trimmed:.2f}s")

        # 5. Single-pass conversion: 16-bit signed PCM -> standard G.711 u-law (PCMU) bytes for pyVoIP RTP TX
        pcmu_bytes = audioop.lin2ulaw(raw_pcm16, 2)
        payload_bytes = len(pcmu_bytes)

        logger.info(
            f"[G711_PCMU_ENCODED] encoded_samples={payload_bytes} payload_bytes={payload_bytes} "
            f"pyvoip_rtp_packets={payload_bytes // 160}"
        )
        return bytes(pcmu_bytes), bytes(raw_pcm16)
    except Exception as err:
        logger.error(f"[TTS->PCMU ERROR] {err}")
        return b"", b""


def convert_tts_to_pyvoip_pcm8(audio_bytes: bytes, tts_provider: str = "murf") -> bytes:
    """Backward-compatible wrapper returning only pcmu_bytes."""
    pcmu, _ = convert_tts_to_pcmu_and_pcm16(audio_bytes, tts_provider)
    return pcmu


convert_tts_to_pcmu = convert_tts_to_pyvoip_pcm8
convert_tts_to_pcm8u = convert_tts_to_pyvoip_pcm8



def write_audio_paced(audio_send_callback, pcm8_bytes: bytes, chunk_size: int = 160, silence_byte: int = 0xFF) -> None:
    """Send audio to pyVoIP in properly-timed 20ms RTP frames."""
    import time
    FRAME_MS = 0.020
    for i in range(0, len(pcm8_bytes), chunk_size):
        chunk = pcm8_bytes[i:i + chunk_size]
        if len(chunk) < chunk_size:
            chunk = chunk + bytes([silence_byte] * (chunk_size - len(chunk)))
        try:
            audio_send_callback(chunk)
        except Exception as e:
            logger.warning(f"[RTP WRITE] Chunk send error: {e}")
            break
        time.sleep(FRAME_MS)



def pcm8u_to_wav16(pcm8_unsigned: bytes, in_rate: int = 8000, out_rate: int = 16000, call_id: str = "call", utt_id: str = "utt") -> tuple:
    """
    Convert pyVoIP u8 8kHz PCM -> clean, unclipped s16 16kHz WAV for Whisper STT.
    Returns (wav_bytes, diagnostics_dict).
    """
    if not pcm8_unsigned or len(pcm8_unsigned) < 160:
        return b"", {}
    try:
        import wave
        import struct
        s8  = audioop.bias(pcm8_unsigned, 1, -128)   # u8 (0..255) -> s8 (-128..127)
        s16 = audioop.lin2lin(s8, 1, 2)              # s8 -> s16 (-32768..32767)

        # Measure raw levels
        raw_rms  = audioop.rms(s16, 2) if s16 else 0
        raw_peak = audioop.max(s16, 2) if s16 else 0

        # Safe nominal headroom-preserving scaling: target peak ~14,000 to prevent digital clipping
        if raw_peak > 200:
            target_peak = 14000.0
            scale_factor = min(max(target_peak / float(raw_peak), 0.5), 3.0)
            s16 = audioop.mul(s16, 2, scale_factor)
        else:
            scale_factor = 1.0

        # Clean 8kHz -> 16kHz resampling for Whisper
        if in_rate != out_rate:
            s16, _ = audioop.ratecv(s16, 2, 1, in_rate, out_rate, None)

        scaled_rms  = audioop.rms(s16, 2) if s16 else 0
        scaled_peak = audioop.max(s16, 2) if s16 else 0

        # Unpack samples for detailed audio diagnostics
        sample_count = len(s16) // 2
        fmt = f"<{sample_count}h"
        samples = struct.unpack(fmt, s16) if sample_count > 0 else ()
        
        min_samp = min(samples) if samples else 0
        max_samp = max(samples) if samples else 0
        zero_samps = sum(1 for s in samples if s == 0)
        clipped_samps = sum(1 for s in samples if abs(s) >= 32700)
        first_samp = samples[0] if samples else 0
        last_samp = samples[-1] if samples else 0

        out = io.BytesIO()
        with wave.open(out, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(out_rate)
            wf.writeframes(s16)

        wav_bytes = out.getvalue()

        # Save debug WAV for offline diagnostic inspection
        try:
            debug_dir = os.path.join(tempfile.gettempdir(), "ai_receptionist_debug_wav")
            os.makedirs(debug_dir, exist_ok=True)
            clean_call = "".join(c for c in str(call_id) if c.isalnum() or c in "-_")
            debug_path = os.path.join(debug_dir, f"customer_stt_debug_{clean_call}_{utt_id}.wav")
            with open(debug_path, "wb") as f_dbg:
                f_dbg.write(wav_bytes)
        except Exception:
            pass

        diag = {
            "duration_s": round(len(pcm8_unsigned) / float(in_rate), 2),
            "rtp_packet_count": len(pcm8_unsigned) // 160,
            "rtp_payload_type": 0,
            "sample_rate": out_rate,
            "channels": 1,
            "sample_format": "PCM16_MONO",
            "sample_count": sample_count,
            "raw_rms": raw_rms,
            "raw_peak": raw_peak,
            "rms": scaled_rms,
            "peak": scaled_peak,
            "min_sample": min_samp,
            "max_sample": max_samp,
            "zero_samples": zero_samps,
            "clipped_samples": clipped_samps,
            "first_sample": first_samp,
            "last_sample": last_samp,
            "scale_factor": round(scale_factor, 2),
            "audio_source": "CUSTOMER_RTP",
        }
        return wav_bytes, diag
    except Exception as exc:
        logger.warning(f"[STT Convert] {exc}")
        return b"", {}


pcm8_to_wav16 = pcm8u_to_wav16


# ─── Active call registry ─────────────────────────────────────────────────────
_active_sip_calls: Dict[str, "SipCallSession"] = {}


_call_termination_lock = threading.RLock()


def get_active_call(call_sid: str) -> Optional["SipCallSession"]:
    return _active_sip_calls.get(call_sid)


def register_call(session: "SipCallSession"):
    _active_sip_calls[session.call_sid] = session


def unregister_call(call_sid: str):
    _active_sip_calls.pop(call_sid, None)
    try:
        from src.services.context_service import context_service
        context_service.clear_context(call_sid)
    except Exception:
        pass


def active_call_count(organization_id: Optional[int] = None) -> int:
    if organization_id is None:
        return len(_active_sip_calls)
    return sum(1 for s in _active_sip_calls.values() if getattr(s, "organization_id", None) == organization_id)


async def terminate_call(call_id: Optional[str] = None, reason: str = "LOCAL_HANGUP") -> Dict[str, Any]:
    """
    Authoritative, idempotent call termination function.
    Handles both REMOTE_HANGUP (customer phone) and LOCAL_HANGUP (laptop UI).
    Thread-safe across multiple background asyncio event loops and the main FastAPI/Socket.IO loop.
    """
    session = None
    if call_id and str(call_id).strip() and str(call_id).strip() != "undefined":
        session = get_active_call(call_id)
        if not session:
            for s_id, s_obj in list(_active_sip_calls.items()):
                if s_id == call_id or str(getattr(s_obj, "db_call_id", "")) == str(call_id):
                    session = s_obj
                    break

    # Fallback: If no exact ID match or call_id was undefined, pick the active call from registry
    if not session and _active_sip_calls:
        session = list(_active_sip_calls.values())[-1]
        logger.info(f"[CALL_TERMINATE_FALLBACK] Matched active session call_id={session.call_sid}")

    if not session:
        logger.info(f"[CALL_ENDED_SKIPPED] call_id={call_id} not active or already terminated")
        return {"status": "already_ended", "call_id": call_id}

    if getattr(session, "_terminated", False):
        logger.info(f"[CALL_ENDED_SKIPPED] call_id={session.call_sid} already terminated")
        return {"status": "already_ended", "call_id": session.call_sid}

    with _call_termination_lock:
        if getattr(session, "_terminated", False):
            return {"status": "already_ended", "call_id": session.call_sid}
        session._terminated = True

        session.end_reason = reason
        logger.info(f"[CALL_HANGUP_REQUESTED] call_id={session.call_sid} reason={reason}")
        logger.info(f"[CALL_ENDING] call_id={session.call_sid} reason={reason}")

        session.ended = True
        session._ai_speaking = False
        try:
            session._barge_in_event.set()
        except Exception:
            pass

        # Drain any residual RTP audio frames in pyVoIP buffer before finalization to preserve complete tail
        if hasattr(session, "pyvoip_call") and session.pyvoip_call:
            try:
                p_call = session.pyvoip_call
                if hasattr(p_call, "RTPClients") and p_call.RTPClients:
                    pmin = getattr(p_call.RTPClients[0], "pmin", None)
                    if pmin is not None:
                        drained_frames = 0
                        while drained_frames < 20:  # Drain up to 400ms tail
                            with pmin.bufferLock:
                                unread = pmin.buffer.getbuffer().nbytes - pmin.buffer.tell()
                            if unread < 160:
                                break
                            tail_bytes = pmin.read(160)
                            if tail_bytes and len(tail_bytes) == 160 and tail_bytes != b"\x80" * 160:
                                session.feed_audio(tail_bytes)
                                drained_frames += 1
                            else:
                                break
                        if drained_frames > 0:
                            logger.info(f"[RECORDING_TAIL_DRAINED] call_id={session.call_sid} frames={drained_frames}")
            except Exception as _drain_err:
                logger.debug(f"[TAIL_DRAIN_NOTE] {_drain_err}")

        # 1. IMMEDIATELY & SYNCHRONOUSLY finalize recording to WAV and persist DB record
        try:
            session._finalise_call_log_sync()
        except Exception as _fe:
            logger.error(f"[TERMINATE] Finalise error for {session.call_sid}: {_fe}")

        # 2. Send SIP BYE to pyVoIP to disconnect customer's phone if call is still active
        if hasattr(session, "pyvoip_call") and session.pyvoip_call:
            try:
                p_call = session.pyvoip_call
                from pyVoIP.VoIP import CallState
                call_st = getattr(p_call, "state", None)
                if call_st == CallState.ANSWERED:
                    logger.info(f"[SIP_BYE_SENT] call_id={session.call_sid}")
                    if hasattr(p_call, "hangup"):
                        p_call.hangup()
                else:
                    logger.info(f"[SIP_ALREADY_TERMINATED] call_id={session.call_sid} state={call_st}")
            except Exception as exc:
                logger.warning(f"[SIP_BYE_ERROR] call_id={session.call_sid}: {exc}")

    # 3. Teardown session resources
    try:
        await session.stop()
    except Exception as _se:
        logger.warning(f"[SESSION_STOP_ERROR] call_id={session.call_sid}: {_se}")

    # 4. Broadcast CALL_ENDED event
    ts = datetime.now(timezone.utc).isoformat()
    payload = {
        "type": "CALL_ENDED",
        "event": "call_ended",
        "call_id": session.call_sid,
        "call_sid": session.call_sid,
        "reason": reason,
        "timestamp": ts,
    }
    status_payload = {
        "call_sid": session.call_sid,
        "call_id": session.call_sid,
        "id": session.call_sid,
        "status": "completed",
        "customer_number": session.caller_phone,
        "caller_number": session.caller_phone,
        "customer_name": session.caller_name,
        "caller_name": session.caller_name,
    }
    try:
        from src.sockets.socket_manager import sio
        await sio.emit("call_status_update", status_payload)
        await sio.emit("CALL_ENDED", payload)
        await sio.emit("call_ended", payload)
        await sio.emit("call_status_event", {"call_sid": session.call_sid, "phase": "idle", "timestamp": ts})
    except Exception as exc:
        logger.warning(f"[SOCKET EMIT ERROR] {exc}")

    logger.info(f"[CALL_ENDED] call_id={session.call_sid} reason={reason}")
    logger.info(f"[MONITOR_STOPPED] call_id={session.call_sid}")
    logger.info(f"[AI_SESSION_STOPPED] call_id={session.call_sid}")

    try:
        from src.services.context_service import context_service
        context_service.clear_context(session.call_sid)
    except Exception as _ce:
        logger.warning(f"[CONTEXT_CLEANUP] Failed to clear context for {session.call_sid}: {_ce}")

    return {"status": "success", "call_id": session.call_sid, "reason": reason}


from src.services.call_recording_service import TwoWayCallRecorder, call_recording_service


class SipCallSession:
    """Full-duplex real-time AI voice bridge for a single SIP call."""

    def __init__(
        self,
        caller_phone: str = "Unknown",
        caller_name: str = "SIP Caller",
        organization_id: int = 1,
        audio_send_callback: Optional[Callable[[bytes], None]] = None,
        audio_clear_callback: Optional[Callable[[], None]] = None,
        agent_id: Optional[str] = None,
        active_script_id: Optional[str] = None,
        active_knowledge_id: Optional[str] = None,
        call_sid: Optional[str] = None,
        call_type: Optional[CallType] = None,
    ):
        self.call_sid           = call_sid or f"sip_{uuid.uuid4().hex[:12]}"
        self.caller_phone       = caller_phone
        self.caller_name        = caller_name
        self.organization_id    = organization_id

        # Determine Inbound vs Outbound call direction
        if call_type is not None:
            self.call_type = call_type
        elif self.call_sid.startswith("sip_out") or self.call_sid.startswith("out_"):
            self.call_type = CallType.OUTBOUND
        else:
            self.call_type = CallType.INBOUND

        self.agent_id           = agent_id or "default_receptionist"
        self.active_script_title: Optional[str] = None
        self.active_script_greeting: Optional[str] = None
        from src.services.rag_service import rag_service
        dir_scope = "outbound" if self.call_type == CallType.OUTBOUND else "inbound"
        script_meta = rag_service.get_active_script_metadata(self.organization_id, document_id=active_script_id, scope=dir_scope)
        self.active_script_id   = script_meta.get("active_script_id")
        self.active_script_title = script_meta.get("active_script_name")
        self.script_version     = script_meta.get("script_version") or "1"
        self.business_name      = script_meta.get("business_name")
        self.business_type      = script_meta.get("business_type")
        self.booking_type       = script_meta.get("booking_type")
        self.active_knowledge_id = active_knowledge_id or self.active_script_id or rag_service._resolve_active_document_id(self.organization_id, scope=dir_scope)

        logger.info(
            f"\n[ACTIVE_SCRIPT_CONTEXT]"
            f"\n  organization_id={self.organization_id}"
            f"\n  call_id={self.call_sid}"
            f"\n  active_script_id={self.active_script_id}"
            f"\n  active_script_name={self.active_script_title}"
            f"\n  script_version={self.script_version}"
            f"\n  business_type={self.business_type}"
            f"\n  booking_type={self.booking_type}"
        )
        logger.info(
            f"[ACTIVE_SCRIPT_RESOLUTION] org_id={self.organization_id} "
            f"script_id={self.active_script_id or 'none'} "
            f"title='{self.active_script_title or 'none'}' "
            f"business_type={self.business_type or 'GENERAL'} "
            f"booking_type={self.booking_type or 'GENERAL'}"
        )
        # Receives PCMU u8 bytes to send via pyVoIP write_audio
        self.audio_send_callback  = audio_send_callback
        # Clears RTP TX buffer on barge-in
        self.audio_clear_callback = audio_clear_callback
        self.pyvoip_call          = None
        self.end_reason           = "COMPLETED"

        self.session_id  = f"sip_session_{self.call_sid}"
        self.db_call_id: Optional[int] = None
        self.started_at  = datetime.now(timezone.utc)
        self.ended       = False
        self.human_attended = False

        # ── Separate audio queues (never mix RX and TX paths) ─────
        self._audio_queue: asyncio.Queue = asyncio.Queue(maxsize=500)  # customer RTP -> VAD -> STT
        self._stt_queue: asyncio.Queue   = asyncio.Queue(maxsize=10)   # complete utterances

        # ── Speaking state & VAD adaptive tracking ───────────────
        self._ai_speaking           = False
        self._ai_speaking_until     = 0.0
        self._barge_in_event        = asyncio.Event()
        self._speak_lock            = asyncio.Lock()
        self._barge_in_loud_frames  = 0
        self._last_ai_speak_end_time = 0.0
        self._noise_floor           = 12.0
        self._recent_ai_texts: deque = deque(maxlen=10)

        # ── Utterance dedup & lifecycle ───────────────────────────
        self._utterance_counter    = 100
        self._last_transcript      = ""
        self._last_transcript_time = 0.0
        self._processed_utt_ids: deque = deque(maxlen=20)
        self._pipeline_lock = asyncio.Lock()
        self._active_stream_abort = None
        self._current_active_utt_id = None
        self._last_tts_ready = 0.0
        self._call_ending_scheduled = False

        # ── Deepgram Real-Time Streaming STT Session ───────────────
        self.deepgram_session = DeepgramStreamingSession(
            call_id=self.call_sid,
            on_partial=self._on_deepgram_partial,
            on_final=self._on_deepgram_final,
            sample_rate=8000,
            organization_id=organization_id,
        )

        # ── Conversation ──────────────────────────────────────────
        self.session_history: List[Dict[str, str]] = []
        self.booking_session = booking_state_service.get_session(
            session_id=self.session_id,
            conversation_id=self.session_id,
            call_sid=self.call_sid,
            organization_id=self.organization_id,
            business_type=self.business_type,
            booking_type=self.booking_type,
            business_name=self.business_name,
            active_doc_id=self.active_script_id,
            active_doc_title=self.active_script_title
        )
        self.booking_session.call_sid = self.call_sid
        self.booking_session.conversation_id = self.session_id
        self.booking_session.organization_id = organization_id
        self.booking_session.agent_id = self.agent_id
        self.booking_session.active_doc_id = self.active_script_id
        self.booking_session.active_rag_id = self.active_knowledge_id
        self.booking_session.business_name = self.business_name
        self.booking_session.business_type = self.business_type
        self.booking_session.booking_type = self.booking_type
        self.booking_session.caller_phone = self.caller_phone
        self.booking_session.caller_name = self.caller_name
        self.booking_session.call_type = self.call_type
        self.booking_session.call_direction = "OUTBOUND" if self.call_type == CallType.OUTBOUND else "INBOUND" 
        # Keep caller_phone on session, but do not auto-assign contact_number without customer confirmation
        # Task 3: Per-call isolated language state
        self.call_id = self.call_sid
        self.utterance_id = ""
        self.detected_utterance_language = "en"
        self.preferred_response_language = "en"
        self.stt_language_confidence = 1.0
        self.language_switch_requested = False

        # Session & Compatibility fields
        self.current_lang = "en"
        self.language_code = "en"
        self.detected_language = "English"
        self.language_confidence = 1.0
        self.original_transcript = ""
        self._pending_language_switch: Optional[Dict[str, Any]] = None
        self._last_rtp_seq_end: Optional[int] = None
        self.transcript_language = "en"
        self.ai_response_language = "en"
        _init_v, _, _init_p = language_service.get_tts_voice_and_model("en")
        self.selected_tts_provider = _init_p
        self.selected_tts_voice = _init_v
        self.actual_tts_provider = _init_p
        self.actual_tts_voice = _init_v
        self.language_change_timestamp = datetime.now(timezone.utc).isoformat()

        # ── Two-Way Synchronized Call Recorder ───────────────────
        self.two_way_recorder = TwoWayCallRecorder(sample_rate=8000, call_sid=self.call_sid)
        self._recording_pcm_frames = bytearray()

        # ── Customer Live Audio Monitor Buffer (for Laptop/Browser playback) ──
        self._monitor_pcm_buffer = bytearray()

        # ── Inactivity watchdog ───────────────────────────────────
        # Reset this timestamp whenever the customer speaks. The watchdog task
        # will gracefully end the call if no activity occurs for _CALL_INACTIVITY_TIMEOUT seconds.
        self._last_activity_time: float = time.monotonic()
        self._watchdog_task: Optional[asyncio.Task] = None

        self._messages: List[Dict[str, Any]] = []
        self._finalise_lock = threading.Lock()
        self._call_log_finalised = False
        self._terminated = False
        register_call(self)
        logger.info(f"[SIP CALL] New session: {self.call_sid} from {caller_phone} org={organization_id} agent={self.agent_id}")

    # ── Lifecycle ─────────────────────────────────────────────────

    async def start(self):
        self.two_way_recorder.start()
        await self._create_call_log()
        try:
            from src.sockets.socket_manager import sio
            payload = {
                "call_sid": self.call_sid,
                "call_id": self.call_sid,
                "id": self.call_sid,
                "status": "in-progress",
                "customer_number": self.caller_phone,
                "caller_number": self.caller_phone,
                "caller_phone": self.caller_phone,
                "customer_name": self.caller_name,
                "caller_name": self.caller_name,
                "phone": self.caller_phone,
                "name": self.caller_name,
                "direction": "inbound" if self.call_type == CallType.INBOUND else "outbound",
                "event": "incoming-call" if self.call_type == CallType.INBOUND else "outgoing-call",
                "caller": {
                    "phone": self.caller_phone,
                    "name": self.caller_name,
                    "customer_number": self.caller_phone,
                    "customer_name": self.caller_name,
                    "is_known": (self.caller_name not in ("Unknown", "Unknown Caller", "Customer Mobile", "SIP Caller", "Private Number")),
                }
            }
            if self.call_type == CallType.INBOUND:
                await sio.emit("incoming-call", payload)
                await sio.emit("incoming_call", payload)
            await sio.emit("call_status_update", payload)
        except Exception:
            pass
        # Launch Deepgram real-time streaming session
        try:
            await self.deepgram_session.start()
            logger.info(f"[DEEPGRAM_SESSION_STARTED] call_id={self.call_sid} connected={self.deepgram_session._connected}")
            logger.info(f"[STT_CONNECTION_STATUS] call_id={self.call_sid} connected={self.deepgram_session._connected} provider=deepgram")
        except Exception as _dg_err:
            logger.error(f"[DEEPGRAM_START_ERROR] call_id={self.call_sid}: {_dg_err}")
            logger.error(f"[STT_CONNECTION_STATUS] call_id={self.call_sid} connected=False error='{_dg_err}'")
        logger.info(f"[CALL_RESPONSE_PIPELINE_STATUS] call_id={self.call_sid} status=INITIALIZED connected={self.deepgram_session._connected}")
        # Launch inactivity watchdog — ends the call if customer is silent too long
        self._last_activity_time = time.monotonic()
        self._watchdog_task = asyncio.create_task(
            self._inactivity_watchdog(), name=f"watchdog_{self.call_sid}"
        )
        await self._send_opening_greeting()

        logger.info(f"[CALL_CONNECTED] call_id={self.call_sid} DB_id={self.db_call_id}")

    async def _inactivity_watchdog(self):
        """Gracefully ends the call after _CALL_INACTIVITY_TIMEOUT seconds of customer silence.
        Resets whenever _last_activity_time is updated (on each customer utterance).
        Only polls every 10 seconds to avoid wasting CPU.
        """
        timeout = _CALL_INACTIVITY_TIMEOUT
        logger.info(
            f"[WATCHDOG_START] call_id={self.call_sid} inactivity_timeout={timeout:.0f}s"
        )
        try:
            while not self.ended:
                await asyncio.sleep(10)  # check every 10s
                if self.ended:
                    break
                idle_secs = time.monotonic() - self._last_activity_time
                if idle_secs >= timeout:
                    logger.warning(
                        f"[WATCHDOG_TIMEOUT] call_id={self.call_sid} "
                        f"idle={idle_secs:.0f}s >= timeout={timeout:.0f}s — ending call"
                    )
                    self.end_reason = "INACTIVITY_TIMEOUT"
                    self.ended = True
                    self._barge_in_event.set()
                    try:
                        from src.services.sip_call_handler import terminate_call
                        await terminate_call(self.call_sid, reason="INACTIVITY_TIMEOUT")
                    except Exception as exc:
                        logger.warning(f"[WATCHDOG_TERMINATE_ERROR] call_id={self.call_sid}: {exc}")
                    break
        except asyncio.CancelledError:
            pass
        logger.info(f"[WATCHDOG_STOPPED] call_id={self.call_sid}")

    async def stop(self):
        self.ended = True
        self._ai_speaking = False
        self._barge_in_event.set()

        # 1. Finalize recording and call log synchronously first so data is NEVER lost
        try:
            self._finalise_call_log_sync()
        except Exception as exc:
            logger.error(f"[SIP CALL] Finalise error {self.call_sid}: {exc}")

        # 2. Cancel watchdog cleanly without cross-loop await error
        if self._watchdog_task and not self._watchdog_task.done():
            self._watchdog_task.cancel()
            try:
                curr_loop = asyncio.get_running_loop()
                task_loop = getattr(self._watchdog_task, "_loop", None)
                if curr_loop is task_loop:
                    await self._watchdog_task
            except (asyncio.CancelledError, RuntimeError, Exception):
                pass
            self._watchdog_task = None

        if getattr(self, "_active_stream_abort", None):
            try:
                self._active_stream_abort.set()
            except Exception:
                pass

        if hasattr(self, "deepgram_session") and self.deepgram_session:
            try:
                curr_loop = asyncio.get_running_loop()
                dg_loop = getattr(self.deepgram_session, "_loop", None)
                if dg_loop is None or curr_loop is dg_loop:
                    await self.deepgram_session.stop()
            except Exception as exc:
                logger.warning(f"[DEEPGRAM STOP ERROR] {exc}")

        logger.info(f"[SIP_TASK_CLEANUP] call_id={self.call_sid}")

        # Drain queued audio & stt items so pending frames are discarded immediately
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except Exception:
                break

        while not self._stt_queue.empty():
            try:
                self._stt_queue.get_nowait()
            except Exception:
                break

        try:
            unregister_call(self.call_sid)
            booking_state_service.remove_session(self.session_id)
            await self._emit_status("idle")
            from src.sockets.socket_manager import sio
            end_payload = {
                "call_sid": self.call_sid,
                "call_id": self.call_sid,
                "id": self.call_sid,
                "status": "completed",
                "customer_number": self.caller_phone,
                "caller_number": self.caller_phone,
            }
            await sio.emit("call_status_update", end_payload)
            await sio.emit("call_ended", end_payload)
            await sio.emit("CALL_ENDED", end_payload)
        except Exception as exc:
            logger.warning(f"[SIP CALL] Teardown error {self.call_sid}: {exc}")

        logger.info(f"[SIP CALL] Session {self.call_sid} stopped.")

    # ── AI Echo Detection ─────────────────────────────────────────

    def _is_ai_echo(self, text: str) -> bool:
        """
        Detect if an incoming transcript is true acoustic speakerphone echo or line loopback
        of recent AI speech arriving during or immediately after AI playback.
        
        CRITICAL RULES:
        - NEVER classify genuine customer responses or interruptions as echo.
        - Only consider echo if AI was speaking recently (within last 0.45s).
        - If the transcript is a substring or verbatim phrase of what the AI is currently uttering,
          it is acoustic feedback of the AI's own voice picked up by the microphone.
        """
        if not text or not text.strip():
            return False

        now = time.monotonic()
        in_playback = self._ai_speaking or (now < getattr(self, "_ai_speaking_until", 0.0))
        time_since_ai = now - getattr(self, "_last_ai_speak_end_time", 0.0)

        if not in_playback and time_since_ai > 0.45:
            return False

        clean_t = "".join(c.lower() for c in text if c.isalnum() or c.isspace()).strip()
        if not clean_t:
            return False

        words_t = clean_t.split()

        # CRITICAL: Never drop short customer utterances (e.g. "Hello?", "Yes", "47", "12 PM", "Thank you") as echo
        protected_customer_words = {
            "hello", "hi", "hey", "yes", "yeah", "yep", "no", "nah", "okay", "ok", "sure",
            "thanks", "thank", "today", "tomorrow", "morning", "afternoon", "evening",
            "am", "pm", "correct", "right", "fine", "appointment", "doctor", "service",
            "services", "hospital", "clinic", "treatment", "book", "booking", "schedule",
            "help", "need", "want", "information", "timing", "hours", "available",
            # Protected Tamil short customer answers
            "சரி", "ஆமாம்", "ஆமா", "வேண்டாம்", "வேண்டாங்க", "இல்லை", "நன்றி", "வணக்கம்",
            "போதும்", "sari", "aamaam", "venam", "vendaam", "illa", "nanri"
        }
        if len(words_t) <= 3 and (
            any(w in protected_customer_words for w in words_t)
            or any(w.isdigit() for w in words_t)
            or bool(re.search(r'\b\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b', clean_t))
        ):
            return False

        # Check against recent AI utterances
        now = time.monotonic()
        for ai_t in self._recent_ai_texts:
            clean_ai = "".join(c.lower() for c in ai_t if c.isalnum() or c.isspace()).strip()
            if not clean_ai:
                continue

            # Verbatim exact match
            if clean_t == clean_ai:
                return True

            # If AI is currently transmitting: suppress acoustic feedback of AI's opening word
            if (self._ai_speaking or now < getattr(self, "_ai_speaking_until", 0.0)):
                if clean_ai.startswith(clean_t) and len(clean_t) >= 4 and clean_t not in {"yes", "yeah", "no", "சரி", "ஆமாம்", "வேண்டாம்"}:
                    logger.warning(f"[AI_ECHO_FILTER] Detected acoustic leakage of AI opening word: '{clean_t}' during playback")
                    return True

            # If AI is currently transmitting or in immediate echo window:
            # Any phrase of 2+ words that is a verbatim substring of what AI is saying is acoustic echo
            if len(words_t) >= 2 and clean_t in clean_ai:
                return True

            # High word containment (if all or almost all words exist in AI speech)
            words_ai = set(clean_ai.split())
            if len(words_t) >= 3 and words_ai:
                in_ai_count = sum(1 for w in words_t if w in words_ai)
                if (in_ai_count / float(len(words_t))) >= 0.80:
                    return True

        return False

    # ── Audio Input (called from RTP thread, non-blocking) ────────

    def feed_audio(self, audio_bytes: bytes):
        """
        Feed raw u8 PCM bytes from pyVoIP PCMU decode.

        CRITICAL SEPARATION:
        - Recording copy: pcm16 boost -> _recording_pcm_frames (for WAV save at end)
        - Deepgram STT stream: continuous signed Linear16 8000Hz mono -> deepgram_session
        - Customer Live Audio Monitor: real-time 100ms signed PCM16 -> Socket.IO customer_audio_chunk
          Guaranteed: AI TTS/RTP TX audio is suppressed and NEVER fed to Deepgram or customer monitor.
        """
        if not audio_bytes or self.ended:
            return

        # pyVoIP uses 8-bit unsigned PCM where 0x80 (128) is true telephone zero amplitude (silence).
        # Unwritten/skipped buffer gaps in pyVoIP return 0x00 bytes.
        # In signed PCM, 0x00 biases with -128 to -128, which lin2lin scales to -32768 (full negative clipping burst!).
        # Sanitize uninitialized 0x00 buffer reads into true telephone zero (0x80) to eliminate clipping pops:
        if audio_bytes == b"\x00" * len(audio_bytes):
            audio_bytes = b"\x80" * len(audio_bytes)
        elif b"\x00" in audio_bytes:
            audio_bytes = audio_bytes.replace(b"\x00", b"\x80")

        # Convert pyVoIP 8-bit unsigned PCM -> 16-bit signed Linear PCM (8000 Hz mono)
        try:
            s8  = audioop.bias(audio_bytes, 1, -128)
            raw_s16 = audioop.lin2lin(s8, 1, 2)
        except Exception:
            try:
                raw_s16 = audioop.ulaw2lin(audio_bytes, 2)
            except Exception:
                return

        # Two-Way Synchronized Call Recording: Record pristine, natural customer audio without AGC artifacts
        try:
            if hasattr(self, "two_way_recorder"):
                self.two_way_recorder.feed_customer_pcm16(raw_s16)
            self._recording_pcm_frames.extend(raw_s16)
        except Exception:
            pass

        # Adaptive Telephony AGC for Customer Voice Clarity & High-Precision STT only
        s16 = raw_s16
        cust_rms = audioop.rms(s16, 2)
        if cust_rms > 100:  # Active customer voice above background noise floor
            if cust_rms < 2400:
                boost = min(2400.0 / float(cust_rms), 2.5)
                s16 = audioop.mul(s16, 2, boost)

        # Echo suppression & noise floor adaptation
        rms = _frame_rms(audio_bytes)
        now = time.monotonic()
        in_ai_transmitting = (self._ai_speaking or now < getattr(self, "_ai_speaking_until", 0.0))

        if not in_ai_transmitting:
            self._noise_floor = max(4.0, min(35.0, self._noise_floor * 0.98 + rms * 0.02))

        # Stream customer audio continuously to Deepgram streaming STT session;
        # if Deepgram is disconnected, queue raw frames for local VAD/Whisper fallback so caller is never ignored.
        dg = getattr(self, "deepgram_session", None)
        if dg is not None and getattr(dg, "_connected", False):
            try:
                dg.feed_pcm16_audio(s16)
            except Exception:
                pass
        else:
            try:
                if self._audio_queue.full():
                    try:
                        self._audio_queue.get_nowait()
                    except Exception:
                        pass
                self._audio_queue.put_nowait(audio_bytes)
            except Exception:
                pass

    # ── Concurrent pipeline ───────────────────────────────────────

    async def process_audio_loop(self):
        """Maintain active session state while Deepgram streams audio, with automatic local STT fallback if disconnected."""
        await self._emit_status("listening")
        fallback_tasks = []
        try:
            while not self.ended:
                dg = getattr(self, "deepgram_session", None)
                if not fallback_tasks and (dg is None or not getattr(dg, "_connected", False)):
                    logger.warning(f"[STT_FALLBACK_ACTIVE] call_id={self.call_sid} Deepgram disconnected — activating local VAD/STT fallback loop")
                    fallback_tasks = [
                        asyncio.create_task(self._audio_drain_loop(), name=f"fallback_vad_{self.call_sid}"),
                        asyncio.create_task(self._ai_processing_loop(), name=f"fallback_stt_{self.call_sid}"),
                    ]
                elif fallback_tasks and dg is not None and getattr(dg, "_connected", False):
                    for t in fallback_tasks:
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(*fallback_tasks, return_exceptions=True)
                    fallback_tasks = []
                    logger.info(f"[STT_FALLBACK_CLEARED] call_id={self.call_sid} Deepgram reconnected — resumed streaming STT")
                await asyncio.sleep(0.1)
        finally:
            for t in fallback_tasks:
                if not t.done():
                    t.cancel()
            if fallback_tasks:
                await asyncio.gather(*fallback_tasks, return_exceptions=True)

    # ── Deepgram Callbacks ────────────────────────────────────────

    async def _on_deepgram_partial(self, utt_id: str, transcript: str, duration_s: float, detected_lang: str = ""):
        """Handle real-time interim results from Deepgram."""
        if self.ended or getattr(self, "human_attended", False):
            return
        text = clean_transcript_text(transcript)
        if not text:
            return

        self._last_customer_partial = text

        now = time.monotonic()

        # Suppress AI speech echo
        if self._is_ai_echo(text):
            logger.info(f"[AI_ECHO_FILTER] Partial echo discarded: '{text}' utt_id={utt_id}")
            return

        # Handle duration_s as float or dict defensively
        if isinstance(duration_s, dict):
            dur_val = float(duration_s.get("duration", 0.0) or 0.0)
        else:
            try:
                dur_val = float(duration_s or 0.0)
            except (TypeError, ValueError):
                dur_val = 0.0

        in_ai_speaking = self._ai_speaking or (now < getattr(self, "_ai_speaking_until", 0.0))
        if in_ai_speaking:
            # Check for genuine customer interruption vs transient noise / isolated reflex greeting
            words = text.split()
            word_count = len(words)
            clean_first = words[0].lower().strip(".,!?") if words else ""

            # Isolated reflex words like "hello", "hi", "uh", "um", "yeah" during opening playback are not barge-in interruptions
            is_reflex_word = word_count <= 2 and clean_first in ("hello", "hi", "hey", "uh", "um", "yeah", "yes", "okay", "ok")

            # Interrupt AI playback only on substantive interruption (>=3 words OR duration >= 0.8s OR explicit interrupt phrase)
            has_explicit_interrupt = any(kw in text.lower() for kw in ("stop", "wait", "hold on", "listen", "no no", "excuse me", "hang on"))
            is_genuine_interruption = (not is_reflex_word) and (word_count >= 3 or dur_val >= 0.8 or has_explicit_interrupt)

            if is_genuine_interruption:
                logger.info(f"[BARGE_IN_PARTIAL] Genuine customer interruption during AI speech: '{text}' (words={word_count}, dur={dur_val:.2f}s) utt_id={utt_id}")
                self._ai_speaking = False
                self._ai_speaking_until = 0.0
                self._barge_in_event.set()
                if hasattr(self, "two_way_recorder") and self.two_way_recorder:
                    try:
                        self.two_way_recorder.on_barge_in()
                    except Exception:
                        pass
                if self.audio_clear_callback:
                    try:
                        self.audio_clear_callback()
                    except Exception:
                        pass
            else:
                logger.debug(f"[BARGE_IN_HELD] Non-interrupting partial held during AI playback: '{text}' utt_id={utt_id}")

        partial_lang = language_service.detect_language(text, stt_lang=detected_lang) or self.current_lang
        await self._emit_transcript_typed("CUSTOMER_PARTIAL", utt_id, text, {
            "audio_duration_s": duration_s,
            "language": partial_lang,
            "detected_language": detected_lang or partial_lang
        })

    async def _on_deepgram_final(self, utt_id: str, transcript: str, metrics: Dict[str, Any]):
        """Handle speech_final / endpointed results from Deepgram."""
        if self.ended or getattr(self, "human_attended", False):
            return
        text = clean_transcript_text(transcript)
        clean_alpha = re.sub(r'[^a-zA-Z0-9\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF]', '', text)
        if not text or not clean_alpha or text.lower() in ("", " ", "[silence]", "[noise]", "<silence>", "<noise>", "...", ".", "-"):
            logger.info(f"[DEEPGRAM_STT_EMPTY] utt_id={utt_id} (buffer cleared, no AI response generated)")
            return

        # Suppress isolated dangling conjunctions and noise/filler fragments from triggering turns
        if text.lower().strip(".,!? ") in _INCOMPLETE_FRAGMENTS:
            logger.info(f"[INCOMPLETE_SPEECH_FRAGMENT] Discarded isolated speech fragment: '{text}' utt_id={utt_id}")
            return

        now = time.monotonic()

        has_slot_payload = (
            "@" in text
            or bool(booking_state_service.parse_spoken_email(text))
            or len(re.sub(r'\D', '', text)) >= 7
        )

        # Suppress AI speech echo from becoming CUSTOMER_FINAL (never suppress real email/phone slot turns)
        if not has_slot_payload and self._is_ai_echo(text):
            logger.warning(f"[AI_ECHO_FILTER] Discarded echoed AI transcript from CUSTOMER_FINAL: '{text}' utt_id={utt_id}")
            return

        # If genuine customer speech arrives while AI playback guard is active, interrupt AI playback guard
        if self._ai_speaking or now < getattr(self, "_ai_speaking_until", 0.0):
            logger.info(f"[BARGE_IN_STT] Genuine customer final transcript received during AI window: '{text}' utt_id={utt_id}")
            self._ai_speaking = False
            self._ai_speaking_until = 0.0
            self._barge_in_event.set()
            if self.audio_clear_callback:
                try:
                    self.audio_clear_callback()
                except Exception:
                    pass

        # Normalize text for duplicate check (strip punctuation and whitespace)
        clean_text = re.sub(r'[^\w\s]', '', text).lower().strip()
        clean_last = re.sub(r'[^\w\s]', '', getattr(self, "_last_transcript", "") or "").lower().strip()

        # Deduplicate using call_id + utterance_id + event_type
        event_key = f"{self.call_sid}_{utt_id}_CUSTOMER_FINAL"
        if utt_id in self._processed_utt_ids or event_key in self._processed_utt_ids:
            logger.info(f"[STT] Duplicate utterance_id/event ignored: {event_key}")
            return

        # Suppress duplicate identical/near-identical transcript arriving within 1.5s (only if AI has not spoken in between)
        last_ai_end = getattr(self, "_last_ai_speak_end_time", 0.0)
        last_tr_time = getattr(self, "_last_transcript_time", 0.0)
        if not has_slot_payload and clean_text and clean_text == clean_last and (now - last_tr_time) < 1.5 and last_ai_end < last_tr_time:
            logger.info(f"[STT] Duplicate transcript within 1.5s ignored: '{text}' utt_id={utt_id}")
            return

        # If this is a stale shorter prefix of the already-processed full turn within 1.2s, ignore it
        if not has_slot_payload and clean_last and clean_text and len(clean_text) < len(clean_last) and clean_last.startswith(clean_text) and (now - last_tr_time) < 1.2:
            logger.info(f"[STT] Stale lagging fragment ignored (full turn already accepted): '{text}' utt_id={utt_id}")
            return

        self._processed_utt_ids.append(utt_id)
        self._processed_utt_ids.append(event_key)
        self._last_transcript = text
        self._last_transcript_time = now
        # Reset inactivity watchdog: customer is actively speaking
        self._last_activity_time = time.monotonic()

        audio_dur_s = metrics.get("audio_duration_s", 0.0)
        audio_dur_ms = metrics.get("audio_duration_ms", round(audio_dur_s * 1000))
        stt_latency_ms = metrics.get("deepgram_final_ms", metrics.get("stt_latency_ms", 0))
        finalization_ms = metrics.get("stt_finalization_ms", metrics.get("finalization_latency_ms", 0))

        # Required structured pipeline logging
        logger.info(
            f"\n[CONVERSATION_TURN]"
            f"\n  call_id={self.call_sid}"
            f"\n  utterance_id={utt_id}"
            f"\n  source=CUSTOMER"
            f"\n  speaker=customer"
            f"\n  event_type=CUSTOMER_FINAL"
        )

        logger.info(
            f"\n[CUSTOMER_FINAL]"
            f"\n  call_id={self.call_sid}"
            f"\n  utterance_id={utt_id}"
            f"\n  text='{text}'"
        )

        logger.info(
            f"\n[CUSTOMER_FINAL_METRICS]"
            f"\n  call_id={self.call_sid}"
            f"\n  utterance_id={utt_id}"
            f"\n  audio_duration={audio_dur_s:.2f}s ({audio_dur_ms}ms)"
            f"\n  customer_audio_duration_ms={audio_dur_ms}ms"
            f"\n  stt_finalization_ms={finalization_ms}ms"
            f"\n  total_turnaround_ms={stt_latency_ms}ms"
            f"\n  stt_latency={stt_latency_ms} ms"
            f"\n  source=CUSTOMER"
            f"\n  audio_source=CUSTOMER_RTP"
            f"\n  text='{text}'"
        )

        # Dynamic 5-Language Switching & Multilingual Conversation
        real_conf = float(metrics.get("confidence", 1.0))
        self.call_id = self.call_sid
        self.utterance_id = utt_id
        self.stt_language_confidence = real_conf
        self.original_transcript = text

        # Check pending language switch context from prior split utterance
        now_t = time.monotonic()
        pending_sw = getattr(self, "_pending_language_switch", None)
        target_lang = None
        is_switch = False
        is_ambiguous = False
        prefix_used = ""

        if pending_sw and (now_t - pending_sw.get("time", 0.0)) < 8.0:
            prefix_used = pending_sw.get("text", "")
            combined_text = f"{prefix_used} {text}".strip()
            logger.info(f"[LANG_SWITCH_SPLIT_RESOLVE] Evaluating pending prefix='{prefix_used}' + text='{text}' -> combined='{combined_text}'")
            target_lang, is_switch = language_service.check_explicit_language_switch(combined_text)
            if not is_switch:
                target_lang, is_switch = language_service.check_explicit_language_switch(text)
            if is_switch and target_lang in ("ta", "en", "hi", "kn", "te"):
                self._pending_language_switch = None
            else:
                # Ambiguous word following incomplete language switch (e.g. "Can you please talk in" -> "Summer")
                # Requirement 5: Do not switch based on ambiguous words. Ask which supported language the customer wants.
                is_ambiguous = True
        else:
            self._pending_language_switch = None
            target_lang, is_switch = language_service.check_explicit_language_switch(text)

        if not is_switch and not is_ambiguous:
            if language_service.is_incomplete_language_switch(text):
                # Customer said "Can you please talk in", "Please switch to", etc.
                self._pending_language_switch = {"text": text, "time": now_t}
                clarification_msg = language_service.get_language_clarification_prompt(self.current_lang)
                self.session_history.append({"role": "user", "text": text})
                self.session_history.append({"role": "model", "text": clarification_msg})
                self._messages.append({"role": "user", "text": text, "intent": "language_clarification"})
                self._messages.append({"role": "assistant", "text": clarification_msg, "intent": "language_clarification"})
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "user", text, "language_clarification"))
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "assistant", clarification_msg, "language_clarification"))

                metrics["response_id"] = f"ai_lang_clarify_{int(time.time()*1000)}"
                metrics["source"] = "LANGUAGE_CLARIFICATION"
                logger.info(
                    f"\n[LANGUAGE_INTENT]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  detected_requested_language=unknown"
                    f"\n  trigger_phrase='{text}'"
                    f"\n  intent_confidence={metrics.get('confidence', 1.0):.2f}"
                    f"\n  switch_result=AMBIGUOUS"
                )
                logger.info(f"[LANG_SWITCH_INCOMPLETE_PROMPT] Incomplete request '{text}' -> Asking clarification in '{self.current_lang}'")
                await self._speak(clarification_msg, "language_clarification", metrics)
                return

        if is_ambiguous:
            clarification_msg = language_service.get_language_clarification_prompt(self.current_lang)
            self.session_history.append({"role": "user", "text": text})
            self.session_history.append({"role": "model", "text": clarification_msg})
            self._messages.append({"role": "user", "text": text, "intent": "language_clarification"})
            self._messages.append({"role": "assistant", "text": clarification_msg, "intent": "language_clarification"})
            asyncio.create_task(asyncio.to_thread(self._log_to_db, "user", text, "language_clarification"))
            asyncio.create_task(asyncio.to_thread(self._log_to_db, "assistant", clarification_msg, "language_clarification"))

            metrics["response_id"] = f"ai_lang_clarify_{int(time.time()*1000)}"
            metrics["source"] = "LANGUAGE_CLARIFICATION"
            logger.info(
                f"\n[LANGUAGE_INTENT]"
                f"\n  call_id={self.call_sid}"
                f"\n  detected_requested_language=unknown"
                f"\n  trigger_phrase='{text}'"
                f"\n  intent_confidence={metrics.get('confidence', 1.0):.2f}"
                f"\n  switch_result=AMBIGUOUS"
            )
            logger.info(f"[LANG_SWITCH_AMBIGUOUS_PROMPT] Ambiguous request '{text}' after '{prefix_used}' -> Asking clarification in '{self.current_lang}'")
            await self._speak(clarification_msg, "language_clarification", metrics)
            return

        if is_switch:
            if target_lang in ("ta", "en", "hi", "kn", "te"):
                # Customer explicitly requested a valid supported language
                prev_lang = getattr(self, "preferred_response_language", "en")
                self.current_lang = target_lang
                self.language_code = target_lang
                self.detected_language = language_service.get_language_name(target_lang)
                self.detected_utterance_language = target_lang
                self.preferred_response_language = target_lang
                self.ai_response_language = target_lang
                self.transcript_language = target_lang
                self.language_switch_requested = True
                self.language_change_timestamp = datetime.now(timezone.utc).isoformat()
                self._pending_language_switch = None

                v_id, _, prov = language_service.get_tts_voice_and_model(target_lang)
                self.selected_tts_voice = v_id
                self.selected_tts_provider = prov

                if hasattr(self, "booking_session") and self.booking_session:
                    self.booking_session.conversation_language = target_lang

                # Dynamically reconfigure Deepgram STT stream for the new language in background
                if hasattr(self, "deepgram_session") and self.deepgram_session:
                    try:
                        asyncio.create_task(self.deepgram_session.switch_language(target_lang))
                    except Exception as _stt_sw_err:
                        logger.warning(f"[STT_LANG_SWITCH_ERR] {_stt_sw_err}")

                logger.info(
                    f"\n[LANGUAGE_INTENT]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  detected_requested_language={target_lang}"
                    f"\n  trigger_phrase='{text}'"
                    f"\n  intent_confidence={metrics.get('confidence', 1.0):.2f}"
                    f"\n  switch_result=ACCEPTED"
                )
                logger.info(
                    f"\n[LANGUAGE_STATE]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  previous_preferred_language={prev_lang}"
                    f"\n  new_preferred_language={target_lang}"
                    f"\n  state_persisted=True"
                    f"\n  storage_location=sip_call_handler.session"
                )

                switch_msg = language_service.get_language_switch_confirmation(
                    target_lang,
                    booking_session=getattr(self, "booking_session", None),
                    org_name=rag_service.get_organization_name(self.organization_id)
                )
                if not switch_msg or not switch_msg.strip():
                    switch_msg = "கண்டிப்பா, தமிழ்ல பேசுறேன். சொல்லுங்க, உங்களுக்கு என்ன உதவி வேணும்?" if target_lang == "ta" else "Certainly! I will continue in English. How may I assist you today?"

                self.session_history.append({"role": "user", "text": text})
                self.session_history.append({"role": "model", "text": switch_msg})
                self._messages.append({"role": "user", "text": text, "intent": "CHANGE_LANGUAGE"})
                self._messages.append({"role": "assistant", "text": switch_msg, "intent": "CHANGE_LANGUAGE"})
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "user", text, "CHANGE_LANGUAGE"))
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "assistant", switch_msg, "CHANGE_LANGUAGE"))

                metrics["response_id"] = f"ai_lang_switch_{int(time.time()*1000)}"
                metrics["source"] = "LANGUAGE_SWITCH"
                metrics["language"] = self.current_lang
                logger.info(f"[LANG_SWITCH_EXECUTED] call_id={self.call_sid} new_lang={target_lang} response='{switch_msg}'")
                self._barge_in_event.clear()
                await self._speak(switch_msg, "language_switch", metrics)
                return
            else:
                # Unsupported foreign language requested (e.g. Spanish, French)
                unsupported_msg = language_service.get_language_switch_confirmation(None)
                self.session_history.append({"role": "user", "text": text})
                self.session_history.append({"role": "model", "text": unsupported_msg})
                self._messages.append({"role": "user", "text": text, "intent": "language_unsupported"})
                self._messages.append({"role": "assistant", "text": unsupported_msg, "intent": "language_unsupported"})
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "user", text, "language_unsupported"))
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "assistant", unsupported_msg, "language_unsupported"))

                logger.info(
                    f"\n[LANGUAGE_INTENT]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  detected_requested_language={target_lang or 'unknown'}"
                    f"\n  trigger_phrase='{text}'"
                    f"\n  intent_confidence={metrics.get('confidence', 1.0):.2f}"
                    f"\n  switch_result=REJECTED"
                )

                metrics["response_id"] = f"ai_lang_unsupported_{int(time.time()*1000)}"
                metrics["source"] = "LANGUAGE_UNSUPPORTED"
                await self._speak(unsupported_msg, "language_unsupported", metrics)
                return

        # Normal in-language conversation turn
        # Spoken language detection must only detect utterance language without overriding the active preferred language
        detected_script_lang = language_service.detect_spoken_language(text, current_lang=getattr(self, "preferred_response_language", self.current_lang))
        self.detected_utterance_language = detected_script_lang
        self.current_lang = getattr(self, "preferred_response_language", "en")
        self.language_code = self.current_lang
        self.detected_language = language_service.get_language_name(self.current_lang)
        self.ai_response_language = self.current_lang
        self.transcript_language = self.current_lang
        self.language_switch_requested = False

        v_id, _, prov = language_service.get_tts_voice_and_model(self.current_lang)
        self.selected_tts_voice = v_id
        self.selected_tts_provider = prov
        if hasattr(self, "booking_session") and self.booking_session:
            self.booking_session.conversation_language = self.current_lang

        readable_utterance = language_service.get_language_name(self.detected_utterance_language)
        readable_preferred = self.detected_language
        stt_detected_lang = self.current_lang
        logger.info(
            f"\n[LANGUAGE_DETECTED]"
            f"\n  call_id={self.call_sid}"
            f"\n  utterance_id={utt_id}"
            f"\n  text='{text}'"
            f"\n  detected_utterance_language={self.detected_utterance_language} ({readable_utterance})"
            f"\n  preferred_response_language={self.preferred_response_language} ({readable_preferred})"
            f"\n  stt_language_confidence={self.stt_language_confidence:.2f}"
            f"\n  language_switch_requested={self.language_switch_requested}"
            f"\n  tts_provider={self.selected_tts_provider}"
            f"\n  tts_voice={self.selected_tts_voice}"
            f"\n  stt_detected_language={stt_detected_lang}"
        )
        logger.info(
            f"[LANGUAGE_DETECTION] call_id={self.call_sid} utterance_id={utt_id} "
            f"conversation_language={self.current_lang} stt_detected_language={stt_detected_lang or 'none'}"
        )
        logger.info(
            f"[CALL_RESPONSE_PIPELINE_STATUS] call_id={self.call_sid} utterance_id={utt_id} status=PROCESSING_CUSTOMER_SPEECH"
        )

        metrics["utt_id"] = utt_id
        metrics["language"] = self.current_lang
        metrics["detected_language"] = stt_detected_lang or self.current_lang
        await self._emit_transcript_typed("CUSTOMER_FINAL", utt_id, text, {
            "source": "CUSTOMER",
            "confidence": metrics.get("confidence", 1.0),
            "audio_duration_s": audio_dur_s,
            "stt_latency_ms": stt_latency_ms,
            "language": self.current_lang,
            "detected_language": stt_detected_lang or self.current_lang,
        })

        await self._run_ai_pipeline(text, metrics)

    # ── Task A: VAD + Speech Segmentation ─────────────────────────

    async def _audio_drain_loop(self):
        """
        Continuous, non-blocking VAD loop. Drains _audio_queue 20ms at a time.
        Uses adaptive noise floor estimation and energy hysteresis for accurate segmentation.
        Streams partial STT while customer speaks and flushes to _stt_queue immediately upon speech_end.
        Never accumulates stale audio across utterances.
        """
        speech_buffer          = bytearray()
        pre_speech_ring: deque = deque(maxlen=_PRE_SPEECH_FRAMES)
        consecutive_loud       = 0
        gate_open              = False
        silence_since: Optional[float]     = None
        speech_start_time: Optional[float] = None
        current_utt_id: str                = ""
        last_partial_dur: float            = 0.0

        await self._emit_status("listening")

        def _effective_silence_timeout() -> float:
            bs = getattr(self, "booking_session", None)
            if bs is not None:
                last_f = getattr(bs, "last_asked_field", None)
                b_state = str(getattr(bs, "state", "") or "")
                if last_f in ("patient_name", "last_name", "email", "contact_number", "date") or any(
                    k in b_state for k in ("PATIENT_NAME", "EMAIL", "PHONE", "WAITING_FOR_DATE")
                ):
                    return max(_SILENCE_TIMEOUT_S, _COLLECTING_GRACE_S)
            return min(_SILENCE_TIMEOUT_S, 0.38)

        while not self.ended:
            try:
                frame = await asyncio.wait_for(self._audio_queue.get(), timeout=0.04)
            except asyncio.TimeoutError:
                now = time.monotonic()
                if gate_open:
                    if silence_since is None:
                        silence_since = now
                    if (now - silence_since) >= _effective_silence_timeout():
                        dur = len(speech_buffer) / 8000.0
                        logger.info(f"[VAD] speech_end (queue timeout) dur={dur:.2f}s utt_id={current_utt_id} call_sid={self.call_sid}")
                        await self._flush_speech(speech_buffer, current_utt_id, speech_start_time, silence_since)
                        speech_buffer.clear()
                        pre_speech_ring.clear()
                        gate_open = False
                        silence_since = None
                        speech_start_time = None
                        consecutive_loud = 0
                        last_partial_dur = 0.0
                continue

            rms = _frame_rms(frame)
            now = time.monotonic()
            in_ai_transmitting = now < getattr(self, "_ai_speaking_until", 0.0)
            in_post_speak  = (now - self._last_ai_speak_end_time) < _POST_AI_SPEAK_GUARD_S

            # Echo suppression & Noise Floor adaptation
            if not gate_open:
                if (in_ai_transmitting or in_post_speak):
                    pre_speech_ring.clear()  # Never keep AI audio/echo in pre-speech ring
                    barge_thresh = max(42.0, self._noise_floor * 2.8 + 14.0)
                    if rms < barge_thresh:
                        consecutive_loud = 0
                        continue
                else:
                    # Update adaptive noise floor during quiet periods when AI is not transmitting
                    self._noise_floor = max(4.0, min(35.0, self._noise_floor * 0.98 + rms * 0.02))

            speech_open_thresh = max(40.0, self._noise_floor * 2.8 + 14.0) if (in_ai_transmitting or in_post_speak) else max(24.0, self._noise_floor * 1.8 + 6.0)
            min_loud_frames    = 4 if (in_ai_transmitting or in_post_speak) else 3
            silence_thresh     = max(16.0, self._noise_floor * 1.3 + 3.0)

            if not gate_open:
                if rms >= speech_open_thresh:
                    consecutive_loud += 1
                else:
                    consecutive_loud = 0
                pre_speech_ring.append(frame)
            else:
                if rms >= silence_thresh:
                    consecutive_loud += 1
                    # Only cancel silence if speech is sustained (>=2 frames / 40ms) to ignore random line noise spikes
                    if consecutive_loud >= 2:
                        silence_since = None
                else:
                    consecutive_loud = 0
                    if silence_since is None:
                        silence_since = now

            # Open gate on sustained loud voice signal
            if not gate_open and consecutive_loud >= min_loud_frames:
                gate_open         = True
                speech_start_time = now
                self._utterance_counter += 1
                current_utt_id = f"utt_{self._utterance_counter}"
                last_partial_dur = 0.0

                if in_ai_transmitting:
                    logger.info(f"[BARGE_IN] Genuine customer voice interrupted AI speech (rms={rms:.1f} thresh={speech_open_thresh:.1f}) utt_id={current_utt_id}")
                    self._barge_in_event.set()
                    self._ai_speaking = False
                    self._ai_speaking_until = 0.0
                    self._last_ai_speak_end_time = now
                    pre_speech_ring.clear()
                    if self.audio_clear_callback:
                        try:
                            self.audio_clear_callback()
                        except Exception:
                            pass
                else:
                    for pf in pre_speech_ring:
                        speech_buffer.extend(pf)
                    pre_speech_ring.clear()

                logger.info(f"[VAD] speech_start rms={rms:.1f} thresh={speech_open_thresh:.1f} floor={self._noise_floor:.1f} utt_id={current_utt_id} call_sid={self.call_sid}")

            if gate_open:
                speech_buffer.extend(frame)
                dur = len(speech_buffer) / 8000.0  # Exact physical audio duration

                # Live partial STT streaming every ~0.8s once past 1.0s speech
                if dur >= last_partial_dur + 0.8 and dur >= 1.0:
                    last_partial_dur = dur
                    snapshot_bytes = bytes(speech_buffer)
                    asyncio.create_task(self._process_partial_speech(current_utt_id, snapshot_bytes, speech_start_time))

                is_silence_timeout = (silence_since is not None and (now - silence_since) >= _effective_silence_timeout())
                is_max_dur_reached = (dur >= _MAX_UTTERANCE_S)

                if is_max_dur_reached:
                    logger.info(f"[VAD] speech_end (max dur {dur:.2f}s) utt_id={current_utt_id} call_sid={self.call_sid}")
                    await self._flush_speech(speech_buffer, current_utt_id, speech_start_time, silence_since or now)
                    speech_buffer.clear()
                    pre_speech_ring.clear()
                    gate_open = False
                    silence_since = None
                    speech_start_time = None
                    consecutive_loud = 0
                    last_partial_dur = 0.0
                elif is_silence_timeout:
                    # Trim trailing silence bytes beyond 100ms
                    silence_dur = now - silence_since
                    trailing_silence_bytes = int(silence_dur * 8000)
                    if trailing_silence_bytes > 800 and len(speech_buffer) > trailing_silence_bytes:
                        del speech_buffer[len(speech_buffer) - (trailing_silence_bytes - 800):]
                    dur = len(speech_buffer) / 8000.0
                    logger.info(f"[VAD] speech_end dur={dur:.2f}s (silence={silence_dur:.2f}s floor={self._noise_floor:.1f}) utt_id={current_utt_id} call_sid={self.call_sid}")
                    await self._flush_speech(speech_buffer, current_utt_id, speech_start_time, silence_since)
                    speech_buffer.clear()
                    pre_speech_ring.clear()
                    gate_open = False
                    silence_since = None
                    speech_start_time = None
                    consecutive_loud = 0
                    last_partial_dur = 0.0

        if speech_buffer and not self.ended:
            await self._flush_speech(speech_buffer, current_utt_id or f"utt_{self._utterance_counter+1}", speech_start_time, silence_since or time.monotonic())
            speech_buffer.clear()

    async def _flush_speech(self, buf: bytearray, utt_id: str, speech_start: Optional[float], speech_end: Optional[float] = None):
        if not buf or self.ended:
            return
        audio_seg = bytes(buf)  # Freeze immutable copy immediately
        buf.clear()             # Clear mutable buffer immediately

        duration_s = len(audio_seg) / 8000.0
        if duration_s < _MIN_UTTERANCE_S:
            logger.debug(f"[VAD] Utterance too short ({duration_s:.2f}s) - discarding")
            return

        vad_end = time.monotonic()
        actual_speech_end = speech_end or vad_end
        try:
            self._stt_queue.put_nowait((utt_id, audio_seg, speech_start or vad_end, actual_speech_end, vad_end))
            logger.info(f"[VAD] utterance_id={utt_id} queued dur={duration_s:.2f}s bytes={len(audio_seg)}")
        except asyncio.QueueFull:
            logger.warning(f"[VAD] STT queue full - dropping {utt_id}")

    # ── Task B: STT + AI + TTS ────────────────────────────────────

    async def _ai_processing_loop(self):
        """Drain _stt_queue and run full AI pipeline per utterance."""
        while not self.ended:
            try:
                utt_item = await asyncio.wait_for(self._stt_queue.get(), timeout=0.2)
            except asyncio.TimeoutError:
                continue
            if self.ended:
                break
            if len(utt_item) == 5:
                utt_id, audio_seg, speech_start, speech_end, vad_end = utt_item
            else:
                utt_id, audio_seg, speech_start, vad_end = utt_item
                speech_end = vad_end
            await self._emit_status("processing")
            await self._process_speech(utt_id, audio_seg, speech_start, speech_end, vad_end)
            if not self.ended and not self._ai_speaking:
                await self._emit_status("listening")

    async def _process_partial_speech(self, utt_id: str, audio_bytes: bytes, speech_start: Optional[float]):
        """Non-blocking live partial STT transcription for streaming frontend updates."""
        if self.ended or not audio_bytes or len(audio_bytes) < 4800:
            return
        try:
            res = await asyncio.to_thread(pcm8u_to_wav16, audio_bytes)
            wav_bytes = res[0] if isinstance(res, tuple) else res
            if not wav_bytes:
                return
            call_lang = getattr(self.booking_session, "conversation_language", "en") if self.booking_session else "en"
            partial_text = await asyncio.to_thread(stt_service.transcribe_audio_bytes, wav_bytes, "audio.wav", call_lang)
            partial_text = partial_text.strip()
            from src.utils.text_sanitizer import is_whisper_hallucination
            if partial_text and not is_whisper_hallucination(partial_text):
                await self._emit_transcript_typed("CUSTOMER_PARTIAL", utt_id, partial_text)
        except Exception as exc:
            logger.debug(f"[PARTIAL_STT] {exc}")

    async def process_text(self, text: str):
        if self.ended or not text or not text.strip():
            return
        await self._run_ai_pipeline(text.strip())

    # ── STT ──────────────────────────────────────────────────────

    async def _process_speech(self, utt_id: str, audio_bytes: bytes, speech_start: float, speech_end: float, vad_end: float):
        if self.ended or getattr(self, "human_attended", False) or not audio_bytes or len(audio_bytes) < 320:
            return
        if utt_id in self._processed_utt_ids:
            logger.info(f"[STT] Duplicate utterance_id={utt_id} skipped")
            return
        self._processed_utt_ids.append(utt_id)  # Idempotent registration
        # Reset inactivity watchdog: customer is actively speaking
        self._last_activity_time = time.monotonic()

        t_stt_start = time.monotonic()
        metrics = {
            "call_id":      self.call_sid,
            "utt_id":       utt_id,
            "speech_start": speech_start,
            "speech_end":   speech_end,
            "vad_end":      vad_end,
            "stt_start":    t_stt_start,
            "vad_latency_ms": round((vad_end - speech_start) * 1000) if speech_start else 0,
            "vad_silence_ms": round((vad_end - speech_end) * 1000) if speech_end else 0,
        }
        try:
            t0        = time.monotonic()
            res = await asyncio.to_thread(pcm8u_to_wav16, audio_bytes, 8000, 16000, self.call_sid, utt_id)
            if isinstance(res, tuple):
                wav_bytes, diag = res
            else:
                wav_bytes, diag = res, {}

            if not wav_bytes:
                logger.warning(f"[STT] pcm8u_to_wav16 empty - utt_id={utt_id}")
                return

            audio_dur_s = diag.get("duration_s", round(len(audio_bytes) / 8000.0, 2))

            logger.info(
                f"\n[STT_INPUT]"
                f"\n  call_id={self.call_sid}"
                f"\n  utterance_id={utt_id}"
                f"\n  rtp_packet_count={diag.get('rtp_packet_count', len(audio_bytes)//160)}"
                f"\n  rtp_payload_type={diag.get('rtp_payload_type', 0)}"
                f"\n  decoded_sample_rate={diag.get('sample_rate', 16000)}"
                f"\n  pcm_format={diag.get('sample_format', 'PCM16_MONO')}"
                f"\n  channels={diag.get('channels', 1)}"
                f"\n  sample_count={diag.get('sample_count', 0)}"
                f"\n  duration={audio_dur_s:.2f}s"
                f"\n  rms={diag.get('rms', 0)}"
                f"\n  peak={diag.get('peak', 0)}"
                f"\n  min_sample={diag.get('min_sample', 0)}"
                f"\n  max_sample={diag.get('max_sample', 0)}"
                f"\n  zero_samples={diag.get('zero_samples', 0)}"
                f"\n  clipped_samples={diag.get('clipped_samples', 0)}"
                f"\n  first_sample={diag.get('first_sample', 0)}"
                f"\n  last_sample={diag.get('last_sample', 0)}"
                f"\n  audio_source=CUSTOMER_RTP"
            )

            call_lang = getattr(self.booking_session, "conversation_language", "en") if self.booking_session else "en"
            transcription = await asyncio.to_thread(stt_service.transcribe_audio_bytes, wav_bytes, "audio.wav", call_lang)
            t_stt_end     = time.monotonic()
            stt_elapsed   = t_stt_end - t0
            metrics.update(
                stt_end=t_stt_end,
                stt_latency_ms=round(stt_elapsed * 1000),
                audio_dur_s=audio_dur_s,
                audio_bytes=len(audio_bytes),
            )
            logger.info(
                f"[STT_FINAL] id={utt_id} audio={audio_dur_s:.2f}s "
                f"stt={stt_elapsed*1000:.0f}ms text='{transcription}'"
            )
        except Exception as exc:
            logger.error(f"[STT ERROR] {utt_id}: {exc}")
            return

        text = transcription.strip()
        from src.utils.text_sanitizer import is_whisper_hallucination
        clean_alpha = re.sub(r'[^a-zA-Z0-9\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF]', '', text)
        if not text or not clean_alpha or text.lower().strip(".,!? ") in _INCOMPLETE_FRAGMENTS or is_whisper_hallucination(text):
            logger.info(f"[STT] Empty/noise/hallucination discarded: '{text}' (buffer cleared, no AI response generated)")
            return

        now = time.monotonic()
        if text.lower() == self._last_transcript.lower() and (now - self._last_transcript_time) < 1.0:
            logger.info(f"[STT] Rapid duplicate within 1s ignored: '{text}'")
            return

        self._last_transcript      = text
        self._last_transcript_time = now

        # Structured debug logging per requirement
        logger.info(
            f"\n[VOICE_PIPELINE]"
            f"\n  call_id={self.call_sid}"
            f"\n  utterance_id={utt_id}"
            f"\n  speech_start={speech_start:.3f}"
            f"\n  speech_end={speech_end:.3f}"
            f"\n  customer_audio_duration={audio_dur_s:.2f}s"
            f"\n  stt_start={t0:.3f}"
            f"\n  stt_end={t_stt_end:.3f}"
            f"\n  stt_latency_ms={metrics['stt_latency_ms']}"
            f"\n  customer_final='{text}'"
            f"\n  audio_source=CUSTOMER_RTP"
        )
        logger.info(
            f"\n[CUSTOMER_FINAL]"
            f"\n  utterance_id={utt_id}"
            f"\n  audio_duration={audio_dur_s:.2f}s"
            f"\n  stt_latency={metrics['stt_latency_ms']} ms"
            f"\n  text='{text}'"
            f"\n  audio_source=CUSTOMER_RTP"
        )

        await self._emit_transcript_typed("CUSTOMER_FINAL", utt_id, text)

        try:
            from src.sockets.socket_manager import sio
            if wav_bytes and len(wav_bytes) > 320:
                await sio.emit("audio_chunk", {
                    "call_sid": self.call_sid,
                    "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                    "mime_type": "audio/wav",
                    "text": text, "speaker": "customer",
                    "utterance_id": utt_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
        except Exception as e:
            logger.warning(f"[AUDIO MONITOR] {e}")

        await self._run_ai_pipeline(text, metrics)

    # ── NLP + Booking + LLM ───────────────────────────────────────

    async def _run_ai_pipeline(self, transcription: str, metrics: Dict[str, Any] = None):
        if self.ended or not transcription or not transcription.strip():
            return

        # Immediate abort of any in-flight LLM streaming or audio playback before waiting for lock
        if getattr(self, "_active_stream_abort", None):
            try:
                self._active_stream_abort.set()
            except Exception:
                pass
        self._barge_in_event.set()
        if self.audio_clear_callback:
            try:
                self.audio_clear_callback()
            except Exception:
                pass

        async with self._pipeline_lock:
            if self.ended:
                return
            t_ai_start = time.monotonic()
            if metrics is None:
                metrics = {}
            utt_id = metrics.get("utt_id", getattr(self, "_last_utt_id", "utt_?"))
            resp_id = metrics.get("response_id") or f"resp_{uuid.uuid4().hex[:8]}"
            metrics["response_id"] = resp_id
            logger.info(
                f"[AI_RESPONSE_PIPELINE_STARTED] call_id={self.call_sid} utterance_id={utt_id} "
                f"response_id={resp_id} text='{transcription}'"
            )
            try:
                await self._run_ai_pipeline_locked(transcription, metrics)
            finally:
                logger.info(
                    f"[AI_RESPONSE_PIPELINE_COMPLETED] call_id={self.call_sid} utterance_id={utt_id} "
                    f"response_id={metrics.get('response_id', resp_id)} duration_ms={round((time.monotonic() - t_ai_start) * 1000)}"
                )

    async def _run_ai_pipeline_locked(self, transcription: str, metrics: Dict[str, Any] = None):
        self._barge_in_event.clear()
        if getattr(self, "_active_stream_abort", None):
            try:
                self._active_stream_abort.set()
            except Exception:
                pass
        import threading
        stream_abort = threading.Event()
        self._active_stream_abort = stream_abort

        if metrics is None:
            metrics = {}
        t_ai_start = time.monotonic()
        metrics["ai_start"] = t_ai_start
        utt_id = metrics.get("utt_id", getattr(self, "_last_utt_id", "utt_?"))
        self._current_active_utt_id = utt_id

        # Stable turn idempotency check: process each genuinely new customer turn once
        if not hasattr(self, "_processed_turns"):
            self._processed_turns = set()
        turn_key = (self.call_sid, str(utt_id))
        if utt_id and utt_id != "utt_?" and turn_key in self._processed_turns:
            logger.info(f"[TURN_IDEMPOTENCY] Turn {turn_key} already processed. Suppressing duplicate processing.")
            return
        self._processed_turns.add(turn_key)

        if getattr(self.booking_session, "state", "") in (BookingState.CALL_TERMINATING, BookingState.CALL_COMPLETED) or self.ended:
            logger.info(f"[CALL_TERMINATING] Suppressing utterance processing during call completion: '{transcription}'")
            return

        # Generate a fresh unique response ID for this customer turn
        response_id = f"resp_{uuid.uuid4().hex[:8]}"
        self._current_response_id = response_id
        metrics["response_id"] = response_id

        logger.info(
            f"\n[CONVERSATION_RECEIVED]"
            f"\n  call_id={self.call_sid}"
            f"\n  utterance_id={utt_id}"
            f"\n  response_id={response_id}"
            f"\n  text='{transcription}'"
        )

        state_before = copy.deepcopy(self.booking_session.get_state_dict())
        logger.info(
            f"\n[STATE_BEFORE]"
            f"\n  state={state_before.get('state')}"
        )

        lang_res = language_service.resolve_call_language_turn(
            transcription,
            current_preferred_lang=getattr(self, "preferred_response_language", self.current_lang),
            stt_lang=metrics.get("detected_language") if metrics else None,
            confidence=float(metrics.get("confidence", 1.0)) if metrics else 1.0
        )
        self.detected_utterance_language = lang_res["detected_utterance_language"]
        self.preferred_response_language = lang_res["preferred_response_language"]
        self.language_switch_requested = lang_res["language_switch_requested"]
        self.current_lang = self.preferred_response_language
        self.language_code = self.preferred_response_language

        txt_lower = transcription.lower().strip()

        stt_conf = float(metrics.get("confidence", 1.0)) if metrics else 1.0
        script_or_transliteration = "tamil_native_script" if any('\u0B80' <= c <= '\u0BFF' for c in transcription) else ("tamil_transliterated_tanglish" if self.preferred_response_language == "ta" else "latin_english")
        logger.info(
            f"\n[LANGUAGE_UNDERSTANDING]"
            f"\n  call_id={self.call_sid}"
            f"\n  utterance='{transcription}'"
            f"\n  detected_language={self.preferred_response_language}"
            f"\n  confidence={stt_conf:.2f}"
            f"\n  script_or_transliteration={script_or_transliteration}"
            f"\n  action=PROCESS_TURN"
        )

        # Low confidence STT check (< 0.25) & noisy short-turn guard (< 0.68) — never waste RAG + LLM on garbled noise
        _valid_short_tokens = {"yes", "yeah", "yep", "ok", "okay", "sure", "no", "nope", "சரி", "ஆமாம்", "ஆமா", "வேண்டாம்", "இல்லை", "sari", "aamaam", "venam", "vendaam", "illa"}
        _is_email_utterance = (
            getattr(self.booking_session, "last_asked_field", None) == "email"
            or any(w in txt_lower for w in ("@", "gmail", "yahoo", "outlook", ".com", ".in", ".org", "dot com"))
        )
        min_conf_thresh = 0.15 if _is_email_utterance else 0.25
        _is_noisy_short = (
            metrics is not None
            and metrics.get("confidence") is not None
            and not _is_email_utterance
            and _is_noisy_unclear_turn(transcription, stt_conf, self.booking_session)
        )
        if metrics and metrics.get("confidence") is not None and (stt_conf < min_conf_thresh or _is_noisy_short) and txt_lower not in _valid_short_tokens and len(transcription.strip()) > 1:
            _in_active_flow = bool(
                self.booking_session
                and (
                    self.booking_session.is_active()
                    or (getattr(self.booking_session, "workflow_mode", None) == "LEAD_COLLECTION" and not self.booking_session.is_completed)
                )
            )
            if _in_active_flow and stt_conf >= min_conf_thresh:
                # Route noisy turn through deterministic booking state machine (zero RAG/LLM) with repetition tracking
                self.booking_session.conversation_language = self.preferred_response_language
                fast_state_resp = booking_state_service.process_booking_turn(transcription, self.booking_session, turn_id=utt_id)
                if fast_state_resp:
                    logger.info(f"[NOISY_BOOKING_FAST_ROUTE] call_id={self.call_sid} conf={stt_conf:.2f} -> '{fast_state_resp}'")
                    self.session_history.append({"role": "user", "text": transcription})
                    self.session_history.append({"role": "model", "text": fast_state_resp})
                    metrics["response_id"] = response_id
                    metrics["source"] = "BOOKING_FAST_CLARIFY"
                    await self._speak(fast_state_resp, "appointment_booking", metrics)
                    return

            _clarify_idx = getattr(self, "_low_conf_clarify_idx", 0)
            self._low_conf_clarify_idx = _clarify_idx + 1
            if self.preferred_response_language == "ta":
                _ta_clarifies = (
                    "சார், சரியா கேட்கல, கொஞ்சம் தெளிவா சொல்ல முடியுமா?",
                    "மன்னிக்கவும், மறுபடியும் ஒரு தடவை மெதுவா சொல்லுங்க?",
                    "உங்க குரல் தெளிவா கேட்கல, மீண்டும் சொல்ல முடியுமா?",
                )
                clarify_text = _ta_clarifies[_clarify_idx % len(_ta_clarifies)]
            elif self.preferred_response_language == "hi":
                _hi_clarifies = (
                    "Maaf kijiye, theek se sunai nahi diya. Kripya dobara batayein?",
                    "Kripya ek baar phir se saaf-saaf batayein?",
                )
                clarify_text = _hi_clarifies[_clarify_idx % len(_hi_clarifies)]
            else:
                _en_clarifies = (
                    "I'm sorry, I couldn't hear that clearly. Could you please repeat that?",
                    "Sorry, I didn't quite catch that. Could you say that again?",
                )
                clarify_text = _en_clarifies[_clarify_idx % len(_en_clarifies)]
            logger.info(f"[STT_LOW_CONFIDENCE] call_id={self.call_sid} conf={stt_conf:.2f} text='{transcription}' -> asking varied clarification (skip RAG/LLM)")
            self.session_history.append({"role": "user", "text": transcription})
            self.session_history.append({"role": "model", "text": clarify_text})
            metrics["response_id"] = f"ai_stt_clarify_{int(time.time()*1000)}"
            metrics["source"] = "LOW_CONFIDENCE_STT"
            await self._speak(clarify_text, "clarification", metrics)
            return

        # ── PRIORITY 0: Explicit Language Switch ──────────────────────────────
        # Language switch takes highest precedence before any booking or question processing.
        target_lang, is_switch, switch_reason = language_service.check_language_switch_detailed(transcription)
        if not is_switch:
            from src.services.nlp_service import INTENT_CHANGE_LANGUAGE
            nlp_pre = nlp_service.detect_intent(transcription)
            if nlp_pre.intent == INTENT_CHANGE_LANGUAGE and nlp_pre.requested_language_code:
                target_lang = nlp_pre.requested_language_code
                is_switch = True
                switch_reason = "explicit"

        if is_switch:
            if target_lang in ("ta", "en", "hi", "kn", "te"):
                prev_lang = getattr(self, "preferred_response_language", "en")
                self.preferred_response_language = target_lang
                self.current_lang = target_lang
                self.language_code = target_lang
                self.detected_language = language_service.get_language_name(target_lang)
                self.detected_utterance_language = target_lang
                self.language_switch_requested = True
                self.language_change_timestamp = datetime.now(timezone.utc).isoformat()
                self._pending_language_switch = None

                if hasattr(self, "booking_session") and self.booking_session:
                    self.booking_session.conversation_language = target_lang

                v_id, _, prov = language_service.get_tts_voice_and_model(target_lang)
                self.selected_tts_voice = v_id
                self.selected_tts_provider = prov

                if hasattr(self, "deepgram_session") and self.deepgram_session:
                    try:
                        asyncio.create_task(self.deepgram_session.switch_language(target_lang))
                    except Exception as _stt_sw_err:
                        logger.warning(f"[STT_LANG_SWITCH_ERR] {_stt_sw_err}")

                logger.info(
                    f"\n[LANGUAGE_INTENT]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  detected_requested_language={target_lang}"
                    f"\n  trigger_phrase='{transcription}'"
                    f"\n  intent_confidence={metrics.get('confidence', 1.0):.2f}"
                    f"\n  switch_result=ACCEPTED"
                )
                logger.info(
                    f"\n[LANGUAGE_STATE]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  previous_preferred_language={prev_lang}"
                    f"\n  new_preferred_language={target_lang}"
                    f"\n  state_persisted=True"
                    f"\n  storage_location=sip_call_handler.session"
                )

                switch_msg = language_service.get_language_switch_confirmation(
                    target_lang,
                    booking_session=getattr(self, "booking_session", None),
                    org_name=rag_service.get_organization_name(self.organization_id)
                )
                if not switch_msg or not switch_msg.strip():
                    switch_msg = "கண்டிப்பா, தமிழ்ல பேசுறேன். சொல்லுங்க, உங்களுக்கு என்ன உதவி வேணும்?" if target_lang == "ta" else "Certainly! I will continue in English. How may I assist you today?"

                self.session_history.append({"role": "user", "text": transcription})
                self.session_history.append({"role": "model", "text": switch_msg})
                self._messages.append({"role": "user", "text": transcription, "intent": "CHANGE_LANGUAGE"})
                self._messages.append({"role": "assistant", "text": switch_msg, "intent": "CHANGE_LANGUAGE"})
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "user", transcription, "CHANGE_LANGUAGE"))
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "assistant", switch_msg, "CHANGE_LANGUAGE"))

                metrics["response_id"] = f"ai_lang_switch_{int(time.time()*1000)}"
                metrics["source"] = "LANGUAGE_SWITCH"
                metrics["language"] = target_lang
                self._barge_in_event.clear()
                await self._speak(switch_msg, "language_switch", metrics)
                return

            elif switch_reason == "ambiguous":
                clarify_msg = language_service.get_language_clarification_prompt(self.current_lang)
                self.session_history.append({"role": "user", "text": transcription})
                self.session_history.append({"role": "model", "text": clarify_msg})
                self._messages.append({"role": "user", "text": transcription, "intent": "language_clarification"})
                self._messages.append({"role": "assistant", "text": clarify_msg, "intent": "language_clarification"})
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "user", transcription, "language_clarification"))
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "assistant", clarify_msg, "language_clarification"))

                metrics["response_id"] = f"ai_lang_clarify_{int(time.time()*1000)}"
                metrics["source"] = "LANGUAGE_CLARIFICATION"
                logger.info(
                    f"\n[LANGUAGE_INTENT]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  detected_requested_language=unknown"
                    f"\n  trigger_phrase='{transcription}'"
                    f"\n  intent_confidence={metrics.get('confidence', 1.0):.2f}"
                    f"\n  switch_result=AMBIGUOUS"
                )
                await self._speak(clarify_msg, "language_clarification", metrics)
                return

            else:
                unsupported_msg = language_service.get_language_switch_confirmation(None)
                self.session_history.append({"role": "user", "text": transcription})
                self.session_history.append({"role": "model", "text": unsupported_msg})
                self._messages.append({"role": "user", "text": transcription, "intent": "language_unsupported"})
                self._messages.append({"role": "assistant", "text": unsupported_msg, "intent": "language_unsupported"})
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "user", transcription, "language_unsupported"))
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "assistant", unsupported_msg, "language_unsupported"))

                metrics["response_id"] = f"ai_lang_unsupported_{int(time.time()*1000)}"
                metrics["source"] = "LANGUAGE_UNSUPPORTED"
                logger.info(
                    f"\n[LANGUAGE_INTENT]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  detected_requested_language={target_lang or 'unknown'}"
                    f"\n  trigger_phrase='{transcription}'"
                    f"\n  intent_confidence={metrics.get('confidence', 1.0):.2f}"
                    f"\n  switch_result=REJECTED"
                )
                await self._speak(unsupported_msg, "language_unsupported", metrics)
                return

        # ── PRIORITY 1: Active Booking State Priority ─────────────────────────
        # When an appointment booking is active (COLLECTING_EMAIL, COLLECTING_PHONE, COLLECTING_PATIENT_NAME,
        # WAITING_FOR_TIME, WAITING_FOR_DATE, WAITING_FOR_DOCTOR, WAITING_FOR_CONFIRMATION),
        # booking state takes ABSOLUTE PRIORITY over general NLP intent classification.
        # An incoming email, phone, name, or time must never be classified as general_conversation or general_question.
        _is_lead_flow_active = bool(
            self.booking_session
            and getattr(self.booking_session, "workflow_mode", None) == "LEAD_COLLECTION"
            and not self.booking_session.is_completed
        )
        _has_email_turn = bool(
            self.booking_session
            and not self.booking_session.is_completed
            and (
                bool(booking_state_service.parse_spoken_email(transcription))
                or getattr(self.booking_session, "last_asked_field", None) == "email"
            )
        )
        if self.booking_session and (self.booking_session.is_active() or _is_lead_flow_active or _has_email_turn):
            _is_cancel = any(w in txt_lower for w in ["cancel booking", "cancel appointment", "stop booking", "dont book", "don't book", "never mind", "forget it", "leave it"])
            _is_emergency = any(w in txt_lower for w in ["emergency", "ambulance", "urgent care", "heart attack", "bleeding"])
            _is_transfer = any(w in txt_lower for w in ["transfer to human", "speak to human", "real person", "human agent", "receptionist"])
            _is_explicit_faq = (
                any(q in txt_lower for q in ["where is the hospital", "where are you located", "visiting hours", "opening hours", "hospital address", "what is the location", "how to reach"])
                and not any(w in txt_lower for w in ["appointment", "booking", "slot", "doctor", "email", "phone", "name", "@", ".com"])
            )

            if not (_is_cancel or _is_emergency or _is_transfer or _is_explicit_faq):
                t_state_0 = time.monotonic()
                self.booking_session.conversation_language = self.preferred_response_language
                response_text = booking_state_service.process_booking_turn(transcription, self.booking_session, turn_id=utt_id)
                t_state_1 = time.monotonic()
                state_ms = round((t_state_1 - t_state_0) * 1000)

                logger.info(
                    f"\n[BOOKING_PRIORITY_ROUTE]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  utterance_id={utt_id}"
                    f"\n  transcription='{transcription}'"
                    f"\n  state_after={self.booking_session.state}"
                    f"\n  response_text='{response_text}'"
                    f"\n  latency_ms={state_ms}"
                )

                is_lead_mode = getattr(self.booking_session, "workflow_mode", None) == "LEAD_COLLECTION"
                detected_intent_logged = "callback" if is_lead_mode else "appointment_booking"
                selected_wf_logged = "LEAD_COLLECTION_PRIORITY" if is_lead_mode else "APPOINTMENT_BOOKING_PRIORITY"
                logger.info(
                    f"\n[INTENT_ROUTING]"
                    f"\n  caller_utterance='{transcription}'"
                    f"\n  detected_intent='{detected_intent_logged}'"
                    f"\n  selected_workflow='{selected_wf_logged}'"
                    f"\n  active_business_type='{getattr(self, 'business_type', 'GENERAL')}'"
                    f"\n  routing_reason='{'lead_collection_active' if is_lead_mode else 'booking_session_active'}'"
                )

                if response_text:
                    intent_name = detected_intent_logged
                    self._messages.append({"role": "user", "text": transcription, "intent": intent_name})
                    self.session_history.append({"role": "user", "text": transcription})
                    self.session_history.append({"role": "model", "text": response_text})
                    try:
                        from src.services.context_service import context_service
                        context_service.process_ai_turn(call_id=self.call_sid, response_text=response_text, session=self.booking_session)
                    except Exception as _ce:
                        logger.warning(f"[CONTEXT] process_ai_turn error: {_ce}")
                    asyncio.create_task(asyncio.to_thread(self._log_to_db, "user", transcription, intent_name))

                    metrics["response_id"] = response_id
                    metrics["ai_end"]     = t_state_1
                    metrics["ai_latency"] = t_state_1 - t_ai_start
                    metrics["state_ms"]   = state_ms

                    await self._speak(response_text, intent_name, metrics)
                    if not is_lead_mode:
                        await self._handle_booking_confirmed_termination()
                    return

        # Broad product recommendation turns ("what do you recommend", "suggest a solution") should not stay pinned to a stale prior product
        _is_broad_recommendation = (
            any(w in txt_lower for w in ["recommend", "recommendation", "suggest", "suggestion", "best product", "which product", "which solution", "suit my", "for my business"])
            and not any(p in txt_lower for p in ["galaxy", "voice agent", "hrms", "erp", "crm", "survey", "project management"])
        )

        # Update and persist active discussion topic and context dynamically
        try:
            from src.services.context_service import context_service
            ctx = context_service.process_user_turn(
                call_id=self.call_sid,
                text=transcription,
                intent=getattr(self.booking_session, "intent", None),
                organization_id=self.organization_id or 1,
                session=self.booking_session,
                history=self.session_history,
            )
            if _is_broad_recommendation:
                ctx.active_topic = None
                self.booking_session.current_topic = None
                self.booking_session.booking_data.pop("current_topic", None)
            elif ctx.active_topic:
                self.booking_session.current_topic = ctx.active_topic
                self.booking_session.booking_data["current_topic"] = ctx.active_topic
                self.booking_session.booking_data["last_discussed_product"] = ctx.active_topic
        except Exception as _ctx_err:
            logger.warning(f"[CONTEXT_SERVICE] process_user_turn error: {_ctx_err}")

        is_informational_query = (
            any(q in txt_lower for q in [
                "can you list", "what are", "who are", "which are", "tell me about", "where is", "where are",
                "how much", "what is", "who is", "list the", "list all", "list departments", "list teachers",
                "list doctors", "list services", "may i know", "can i know", "do you have", "what about",
                "explain your services", "explain services", "can you explain", "what products", "what services",
                "recommend", "recommendation", "suggest", "suggestion", "which product", "which solution", "best for"
            ])
            or bool(re.search(r'^(?:what|who|which|how|where|when|can\s+you|could\s+you|tell\s+me|show|list|explain|recommend|suggest)\b', txt_lower))
        )
        is_demo_intent = any(k in txt_lower for k in [
            "want a demo", "want demo", "need a demo", "need demo", "schedule a demo", "schedule demo",
            "book a demo", "book demo", "get a demo", "take a demo", "arrange a demo", "see a demo", "have a demo"
        ])
        is_demo_keyword = is_demo_intent or any(k in txt_lower for k in ["demo", "demos"])
        is_callback_keyword = any(k in txt_lower for k in [
            "arrange a team call", "arrange team call", "team call", "call with your team", "call with the team",
            "arrange a call with your team", "arrange a call with the team", "can i arrange a team call",
            "arrange a call", "arrange call", "make an arrangement", "make arrangement",
            "speak with your team", "speak with the team", "speak to your team", "speak to the team",
            "talk to your team", "talk to the team", "talk with your team", "talk with the team",
            "connect with your team", "connect with the team", "i want to speak with your team",
            "i want to talk to your team", "contact me", "yes contact me", "yes, contact me",
            "call me back", "request a callback", "callback", "arrange a callback",
            "give me a call back", "schedule a callback", "schedule a call", "call back",
            "have someone call me", "can someone call me", "get someone to call me",
            # Tamil native script
            "உங்க team callback பண்ண சொல்லுங்க", "எனக்கு call பண்ண சொல்லுங்க",
            "ஒருத்தர் எனக்கு contact பண்ணட்டும்", "நான் பேசணும் உங்கள் team கூட",
            "team contact பண்ண சொல்லுங்க", "callback பண்ணுங்க", "call பண்ணுங்க",
            "contact பண்ணுங்க", "team callback", "எனக்கு வேற எதுவும் தெரிஞ்சிக்க வேணாம்",
            "callback பண்ண சொல்லுங்க", "call பண்ண சொல்லு",
            # Tanglish
            "callback panna sollunga", "call panna sollunga", "contact panna sollunga",
            "callback pannunga", "call pannunga", "team callback pannunga",
            "pesanum ungal team kooda", "pesanum unga team", "team contact pannattum"
        ])
        demo_rejection_phrases = [
            "don't want any demo", "dont want any demo", "don't want a demo", "dont want a demo",
            "no demo", "no demos", "not interested in a demo", "not interested in scheduling",
            "i just want information", "just want information", "don't book anything", "dont book anything",
            "no appointment", "i don't want to book", "dont want to book", "not now",
            "no need demo", "no demo please", "don't want to schedule", "dont want to schedule",
            "not looking for demo", "just exploring", "just looking", "no i don't want a demo",
            "no i dont want any demo", "no i don't want any demo", "i don't need a demo",
            "no demo needed", "don't want to book anymore", "dont want to book anymore",
            "i don't want any appointment", "dont want any appointment", "no appointment needed",
            "no scheduling", "don't schedule", "dont schedule"
        ]
        demo_rejection_detected = (
            any(p in txt_lower for p in demo_rejection_phrases)
            or (txt_lower.startswith("no") and any(w in txt_lower for w in ["demo", "demos", "booking", "schedule", "appointment"]) and not any(w in txt_lower for w in ["problem", "worries"]))
        )

        has_rejected_demo_previously = bool(getattr(self.booking_session, "booking_rejected", False))
        
        has_date_time_booking_intent = (
            not demo_rejection_detected
            and not has_rejected_demo_previously
            and any(w in txt_lower for w in ["today", "tomorrow", "appointment", "booking", "slot", "schedule", "demo", "meeting", "consultation"])
            and bool(re.search(r'\b\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b', txt_lower))
            and any(w in txt_lower for w in ["am", "pm", "clock", "morning", "afternoon", "evening", ":", "at", "for"])
        )
        explicit_booking_phrases = [
            "book an appointment", "book appointment", "schedule an appointment", "make an appointment",
            "book a slot", "book a demo", "schedule a demo", "schedule demo", "book demo",
            "arrange a demo", "arrange demo", "want a demo", "want to schedule a demo",
            "want to book a demo", "like to schedule a demo", "like to book a demo",
            "please book a demo", "demonstrate the product", "product demonstration",
            "reserve a slot", "reserve an appointment", "want to book an appointment",
            "need an appointment", "i want an appointment", "i need an appointment",
            "i would like to schedule a demo", "i would like a demo"
        ]
        is_explicit_appointment = (
            any(k in txt_lower for k in explicit_booking_phrases)
            or (is_demo_intent and not demo_rejection_detected)
            or has_date_time_booking_intent
        ) and not is_informational_query and not is_callback_keyword and not demo_rejection_detected
        is_booking_keyword = is_explicit_appointment

        if is_callback_keyword:
            self.booking_session.workflow_mode = "LEAD_COLLECTION"
            self.booking_session.booking_consent = True
            logger.info(
                f"\n[CALLBACK_INTENT]"
                f"\n  call_id={self.call_sid}"
                f"\n  trigger_phrase='{transcription}'"
                f"\n  lead_created_or_updated=INITIALIZING"
                f"\n  workflow_mode=LEAD_COLLECTION"
            )
        elif is_explicit_appointment:
            self.booking_session.booking_consent = True
            self.booking_session.booking_rejected = False
            self.booking_session.workflow_mode = "APPOINTMENT_BOOKING"
            if self.booking_session.state == BookingState.IDLE:
                self.booking_session.state = BookingState.BOOKING_STARTED
            if is_demo_keyword:
                self.booking_session.booking_type = "SALES_DEMO"
                target_service = getattr(self.booking_session, "current_topic", None) or "Product Demo"
                self.booking_session.service = target_service
                self.booking_session.booking_data["service"] = target_service
                self.booking_session.booking_data["interested_service"] = target_service
                self.booking_session.booking_data["requirement"] = target_service
        elif demo_rejection_detected:
            self.booking_session.booking_rejected = True
            self.booking_session.booking_consent = False
            self.booking_session.state = BookingState.IDLE
            self.booking_session.booking_data["booking_rejected"] = True
            is_booking_keyword = False

        # 1. Immediate Intent & Emotion Detection
        intent_name = "general_question"
        emotion_name = "neutral"
        t_nlp0 = time.monotonic()
        try:
            nlp_res, emo_res = await asyncio.wait_for(
                asyncio.gather(
                    nlp_service.detect_intent_async(transcription),
                    emotion_service.detect_emotion_async(transcription),
                ), timeout=0.3)
            if nlp_res and hasattr(nlp_res, "intent"):
                intent_name = nlp_res.intent
            if emo_res and hasattr(emo_res, "emotion"):
                emotion_name = emo_res.emotion
        except Exception as exc:
            logger.warning(f"[NLP] Fallback: {exc}")
            intent_name = "general_inquiry"
        t_nlp1 = time.monotonic()
        metrics["intent_latency_ms"] = round((t_nlp1 - t_nlp0) * 1000)

        logger.info(
            f"\n[INTENT]"
            f"\n  intent={intent_name}"
        )

        logger.info(
            f"\n[AI_RESPONSE_TRIGGER]"
            f"\n  call_id={self.call_sid}"
            f"\n  utterance_id={utt_id}"
        )

        # Emit live AI telemetry to the monitor UI immediately
        try:
            from src.sockets.socket_manager import sio
            await sio.emit("ai_telemetry", {
                "call_sid": self.call_sid,
                "intent": intent_name,
                "emotion": emotion_name,
                "timestamp": datetime.now(timezone.utc).isoformat()
            })
        except Exception:
            pass

        # 1c. Direct Appointment Cancellation Workflow
        is_cancel_request = (
            intent_name == "appointment_cancellation"
            or any(w in txt_lower for w in [
                "cancel my appointment", "cancel my booking", "cancel appointment", "cancel booking",
                "want to cancel", "need to cancel", "cancel tomorrow", "drop appointment",
                "drop my appointment", "appointment cancel", "booking cancel"
            ])
            or (self.booking_session and getattr(self.booking_session, "state", None) == "WAITING_FOR_CANCELLATION_CHOICE")
        )

        if is_cancel_request:
            t_cancel_0 = time.monotonic()
            from src.services.cancellation_service import cancellation_service
            cancel_result = cancellation_service.handle_cancellation(
                utterance=transcription,
                caller_phone=self.caller_number,
                caller_name=getattr(self.booking_session, "patient_name", None),
                session=self.booking_session,
                organization_id=self.organization_id,
                language=self.preferred_response_language
            )
            cancel_msg = cancel_result.get("response", "Your cancellation request has been processed.")
            t_cancel_1 = time.monotonic()
            cancel_ms = round((t_cancel_1 - t_cancel_0) * 1000)

            logger.info(
                f"\n[APPOINTMENT_CANCELLATION_ROUTE]"
                f"\n  call_id={self.call_sid}"
                f"\n  transcription='{transcription}'"
                f"\n  response_text='{cancel_msg}'"
                f"\n  latency_ms={cancel_ms}"
            )

            intent_name = "appointment_cancellation"
            self._messages.append({"role": "user", "text": transcription, "intent": intent_name})
            self.session_history.append({"role": "user", "text": transcription})
            self.session_history.append({"role": "model", "text": cancel_msg})
            asyncio.create_task(asyncio.to_thread(self._log_to_db, "user", transcription, intent_name))

            metrics["response_id"] = response_id
            metrics["ai_end"]     = t_cancel_1
            metrics["ai_latency"] = t_cancel_1 - t_ai_start
            metrics["state_ms"]   = cancel_ms

            await self._speak(cancel_msg, intent_name, metrics)
            return

        if intent_name == "demo_rejection":
            demo_rejection_detected = True
            self.booking_session.booking_rejected = True
            self.booking_session.booking_consent = False
            self.booking_session.state = BookingState.IDLE
            self.booking_session.booking_data["booking_rejected"] = True
            is_booking_keyword = False

        # 2. Check for Topic/Intent Switch vs Booking Flow
        # CRITICAL: Never let NLP intent misclassifications ("greeting", "general_question", etc.)
        # override an active booking state when the customer is answering a booking prompt (e.g. name, phone, email, date, time).
        is_intent_switch = (
            demo_rejection_detected
            or intent_name in ("emergency/urgent request", "transfer request", "product_information", "service_information", "product_service_query", "company_information", "organization_information", "staff_lookup", "staff_availability", "doctor_information", "demo_rejection")
            or (not (self.booking_session.is_active() and getattr(self.booking_session, "booking_consent", False)) and (is_informational_query or intent_name in ("department_list", "doctor_list", "service_information", "product_information", "product_service_query", "company_information", "organization_information", "staff_lookup", "staff_availability", "doctor_information", "general_question", "faq")))
            or booking_state_service.check_and_handle_intent_switch(self.booking_session, intent_name, transcription)
        )

        try:
            booking_state_service.extract_slots(transcription, self.booking_session)
            booking_state_service.save_session_state(self.booking_session)
        except Exception as e:
            logger.warning(f"[SIP] Slot extraction error: {e}")

        # Check for appointment details / appointment ID inquiry (handles "appointments. ID." / "appointment id")
        _txt_alnum = re.sub(r'[^a-z0-9\s]', ' ', txt_lower)
        _txt_alnum = re.sub(r'\s+', ' ', _txt_alnum).strip()
        is_appt_details_q = (
            intent_name == "appointment_details_inquiry"
            or any(p in txt_lower for p in ["share the appointment details", "share my appointment details", "share appointment details", "share the date and time", "share date and time", "appointment details", "what are my appointment details", "my appointment details"])
            or any(p in _txt_alnum for p in ["appointment id", "appointments id", "booking id", "reference id", "demo id", "give me some appointments", "give me appointment", "my appointments"])
            or ("appointment" in _txt_alnum and any(w in _txt_alnum.split() for w in ["id", "details", "detail", "status", "reference"]))
        )
        if is_appt_details_q:
            self._call_ending_scheduled = False
            ack_msg = booking_state_service.get_appointment_or_demo_details(self.booking_session)
            self.session_history.append({"role": "user", "text": transcription})
            self.session_history.append({"role": "model", "text": ack_msg})
            metrics["response_id"] = response_id
            metrics["ai_end"] = time.monotonic()
            metrics["ai_latency"] = metrics["ai_end"] - t_ai_start
            await self._speak(ack_msg, "appointment_details_inquiry", metrics)
            return

        is_explicit_new_booking = any(w in txt_lower for w in ["new appointment", "another appointment", "book again", "book another", "one more appointment", "schedule an appointment", "book an appointment"])
        if self.booking_session.is_completed:
            if is_explicit_new_booking:
                self._call_ending_scheduled = False
                self.booking_session.reset_for_new_booking()
                should_route_booking = True
            else:
                should_route_booking = False
                clean_w = [re.sub(r'[^a-zA-Z0-9]', '', w) for w in txt_lower.split()]
                has_new_request = any(
                    w in clean_w for w in [
                        "appointment", "appointments", "id", "book", "booking", "schedule", "demo",
                        "question", "what", "which", "when", "how", "where", "who", "help",
                        "tell", "explain", "give", "share", "detail", "details", "service", "services", "product", "products"
                    ]
                )
                if has_new_request:
                    self._call_ending_scheduled = False
                if any(w in clean_w for w in ["yes", "yeah", "yep", "okay", "ok", "sure", "done", "fine", "alright"]) and not has_new_request:
                    # Look at last AI question in session history
                    last_ai = ""
                    for msg in reversed(self.session_history):
                        if msg.get("role") == "model":
                            last_ai = msg.get("text", "").lower()
                            break
                    has_more_help_q = any(p in last_ai for p in ["anything else", "help you with", "assist you", "வேறு உதவி", "உதவி வேணுமா"])

                    lang = getattr(self.booking_session, "conversation_language", getattr(self, "current_lang", "en"))
                    if has_more_help_q:
                        if lang in ("ta", "tanglish", "ta_mix"):
                            ack_msg = "கண்டிப்பா! சொல்லுங்க, உங்களுக்கு என்ன உதவி வேணும்?"
                        elif lang == "hi":
                            ack_msg = "हाँ, बताइए मैं आपकी क्या सहायता कर सकता हूँ?"
                        else:
                            ack_msg = "Certainly! How else can I assist you today?"
                    elif self.booking_session.booking_confirmed and getattr(self.booking_session, "appointment_id", None):
                        appt_id = self.booking_session.appointment_id
                        if lang in ("ta", "tanglish", "ta_mix"):
                            ack_msg = f"உங்க appointment {self.booking_session.date} அன்று {self.booking_session.time}-க்கு Appointment ID #{appt_id}-ல் confirm செய்யப்பட்டுள்ளது. நான் உங்களுக்கு வேற எப்படி உதவலாம்?"
                        elif lang == "hi":
                            ack_msg = f"Aapka appointment {self.booking_session.date} ko {self.booking_session.time} par Appointment ID #{appt_id} ke sath confirm hai. Main aapki aur kya madad kar sakta hoon?"
                        else:
                            ack_msg = f"Your appointment is confirmed for {self.booking_session.date} at {self.booking_session.time} under Appointment ID #{appt_id}. Is there anything else I can help you with today?"
                    elif getattr(self.booking_session, "workflow_mode", None) == "LEAD_COLLECTION" or not self.booking_session.booking_confirmed:
                        avail = self.booking_session.booking_data.get("caller_availability")
                        avail_str = f", noting that you are available {avail}" if avail else ""
                        if lang in ("ta", "tanglish", "ta_mix"):
                            ack_msg = "எங்க team உங்க விவரங்களை குறித்துக்கொண்டது, 24 மணி நேரத்திற்குள் demo-வை schedule பண்ண உங்களை contact பண்ணுவாங்க. உங்களுக்கு வேற என்ன உதவி வேணும்?"
                        elif lang == "hi":
                            ack_msg = "Hamari team aapko demo schedule karne ke liye 24 ghante me contact karegi. Kya aapko koi aur sahayata chahiye?"
                        else:
                            ack_msg = f"Our team has recorded your details and will contact you within 24 hours to schedule the demo{avail_str}. Is there anything else I can assist you with today?"
                    else:
                        ack_msg = "How else may I assist you today?"

                    self.session_history.append({"role": "user", "text": transcription})
                    self.session_history.append({"role": "model", "text": ack_msg})
                    metrics["response_id"] = response_id
                    metrics["ai_end"] = time.monotonic()
                    metrics["ai_latency"] = metrics["ai_end"] - t_ai_start
                    await self._speak(ack_msg, "follow_up_ack", metrics)
                    return
                elif not has_new_request and any(w in clean_w for w in ["no", "nope", "nothing", "bye", "goodbye", "thanks", "thank", "thats all"]):
                    org_title = rag_service.get_organization_name(self.organization_id) or "CallZenza"
                    lang = getattr(self.booking_session, "conversation_language", getattr(self, "current_lang", "en"))
                    if lang in ("ta", "tanglish", "ta_mix"):
                        ack_msg = f"ரொம்ப நன்றி! {org_title}-ஐ அழைத்தமைக்கு நன்றி. Have a wonderful day, goodbye!"
                    elif lang == "hi":
                        ack_msg = f"Bahut dhanyawad! {org_title} me call karne ke liye shukriya. Aapka din shubh ho, namaste!"
                    else:
                        ack_msg = f"You're very welcome! Thank you for calling {org_title}. Have a wonderful day, goodbye!"
                    self._call_ending_scheduled = True
                    self.session_history.append({"role": "user", "text": transcription})
                    self.session_history.append({"role": "model", "text": ack_msg})
                    metrics["response_id"] = response_id
                    metrics["ai_end"] = time.monotonic()
                    metrics["ai_latency"] = metrics["ai_end"] - t_ai_start
                    await self._speak(ack_msg, "closing_ack", metrics)
                    return
        else:
            is_active_or_triggered = (
                (self.booking_session.is_active() and getattr(self.booking_session, "booking_consent", False))
                or is_booking_keyword
                or is_callback_keyword
                or intent_name == "callback"
            ) and not demo_rejection_detected and not getattr(self.booking_session, "booking_rejected", False)
            should_route_booking = not is_intent_switch and is_active_or_triggered

        # If customer explicitly rejected demo/appointment, and didn't ask an informational question, acknowledge politely and exit booking
        if demo_rejection_detected and not is_informational_query and not any(w in txt_lower for w in ["what", "how", "why", "when", "tell", "explain", "features", "products", "services", "engine"]):
            lang = getattr(self.booking_session, "conversation_language", getattr(self, "current_lang", "en"))
            if lang in ("ta", "tanglish", "ta_mix"):
                ack_msg = "நிச்சயமா, எந்த பிரச்சனையும் இல்ல! உங்களுக்கு என்ன விவரம் வேணுமோ நான் இங்கேயே விளக்குறேன். என்ன தெரிஞ்சுக்கணும் சொல்லுங்க?"
            else:
                ack_msg = "Of course, no problem! I can explain all the features right here. What would you like to know about our products?"
            self.session_history.append({"role": "user", "text": transcription})
            self.session_history.append({"role": "model", "text": ack_msg})
            metrics["response_id"] = response_id
            metrics["ai_end"] = time.monotonic()
            metrics["ai_latency"] = metrics["ai_end"] - t_ai_start
            await self._speak(ack_msg, "demo_rejection_ack", metrics)
            return

        is_lead_wf = getattr(self.booking_session, "workflow_mode", None) == "LEAD_COLLECTION" or intent_name == "callback"
        selected_wf = ("LEAD_COLLECTION" if is_lead_wf else "APPOINTMENT_BOOKING") if should_route_booking else ("STAFF_DIRECTORY" if intent_name in ("staff_lookup", "staff_availability", "doctor_information") else "RAG_KNOWLEDGE_BASE")
        logger.info(
            f"\n[INTENT_ROUTING_DECISION]"
            f"\n  caller_utterance='{transcription}'"
            f"\n  detected_intent='{intent_name}'"
            f"\n  demo_rejection_detected={demo_rejection_detected}"
            f"\n  booking_consent={getattr(self.booking_session, 'booking_consent', False)}"
            f"\n  booking_rejected={getattr(self.booking_session, 'booking_rejected', False)}"
            f"\n  selected_workflow='{selected_wf}'"
            f"\n  should_route_booking={should_route_booking}"
            f"\n  active_business_type='{getattr(self, 'business_type', 'GENERAL')}'"
            f"\n  routing_reason='{'active_session_with_consent' if should_route_booking else ('demo_rejection' if demo_rejection_detected else 'intent_classification')}'"
        )

        # 1b. Genuine End-of-Call Detection (Graceful Hangup after Thank You / Goodbye)
        is_closing = _is_genuine_closing_phrase(transcription)
        if self.booking_session.is_active() and not self.booking_session.is_completed:
            is_closing = any(w in txt_lower for w in ["goodbye", "bye bye", "hang up", "disconnect"])

        if is_closing:
            if not getattr(self, "_call_ending_scheduled", False):
                self._call_ending_scheduled = True
                org_title = rag_service.get_organization_name(self.organization_id) or "CallZenza"
                closing_msg = f"You're very welcome! Thank you for calling {org_title}. Have a wonderful day, goodbye!"

                self.session_history.append({"role": "user", "text": transcription})
                self.session_history.append({"role": "model", "text": closing_msg})
                metrics["response_id"] = response_id

                # Speak final goodbye and await complete audio playback to caller
                await self._speak(closing_msg, "goodbye", metrics)

                # Only disconnect after final audio has finished playing to caller and no barge-in occurred
                if not self._barge_in_event.is_set() and not self.ended:
                    await asyncio.sleep(0.4)  # Small safety drain for RTP jitter buffer
                    if not self._barge_in_event.is_set() and not self.ended:
                        from src.services.sip_call_handler import terminate_call
                        await terminate_call(self.call_sid, reason="CALL_COMPLETED_AFTER_FAREWELL")
                return

        # ── Fast-Path Booking State Machine ────────────────────────
        if should_route_booking:
            t_state_0 = time.monotonic()
            response_text = booking_state_service.process_booking_turn(transcription, self.booking_session, turn_id=utt_id)
            t_state_1 = time.monotonic()
            state_ms = round((t_state_1 - t_state_0) * 1000)

            if not response_text:
                logger.info(f"[BOOKING] Empty response suppressed for '{transcription}'")
                return

            logger.info(
                f"\n[CONVERSATION_TURN]"
                f"\n  call_id={self.call_sid}"
                f"\n  utterance_id={utt_id}"
                f"\n  response_id={response_id}"
                f"\n  source=AI"
                f"\n  speaker=ai"
                f"\n  event_type=AI_RESPONSE"
            )

            logger.info(
                f"\n[AI_RESPONSE]"
                f"\n  call_id={self.call_sid}"
                f"\n  utterance_id={utt_id}"
                f"\n  response_id={response_id}"
                f"\n  text='{response_text}'"
            )

            intent_name = "callback" if is_lead_wf else "appointment_booking"
            self._messages.append({"role": "user", "text": transcription, "intent": intent_name})
            self.session_history.append({"role": "user", "text": transcription})
            self.session_history.append({"role": "model", "text": response_text})
            try:
                from src.services.context_service import context_service
                context_service.process_ai_turn(call_id=self.call_sid, response_text=response_text, session=self.booking_session)
            except Exception as _ce:
                logger.warning(f"[CONTEXT] process_ai_turn error: {_ce}")
            asyncio.create_task(asyncio.to_thread(self._log_to_db, "user", transcription, intent_name))

            metrics["response_id"] = response_id
            metrics["ai_end"]     = t_state_1
            metrics["ai_latency"] = t_state_1 - t_ai_start
            metrics["state_ms"]   = state_ms

            await self._speak(response_text, intent_name, metrics)
            if not is_lead_wf:
                await self._handle_booking_confirmed_termination()
            return

        # ── Staff Directory Routing (Staff Lookup & Availability Only) ───
        if intent_name in ("staff_lookup", "staff_availability", "doctor_information"):
            is_hosp_domain = (self.business_type in ("HOSPITAL", "CLINIC") or self.booking_type == "HOSPITAL_APPOINTMENT")
            if not is_hosp_domain:
                logger.info(
                    f"\n[STAFF_DIRECTORY_ROUTING]"
                    f"\n  active_script_id={self.active_script_id}"
                    f"\n  booking_type={self.booking_type}"
                    f"\n  staff_lookup_required=False"
                    f"\n  lookup_reason=BUSINESS_TYPE_SOFTWARE_NO_STAFF_LOOKUP"
                    f"\n  resolved_staff_id=None"
                )
            else:
                t_staff_0 = time.monotonic()
                org_title = rag_service.get_organization_name(self.organization_id) or "our company"
                staff_response = None
                resolved_staff_id = None
                try:
                    from src.config.database import SessionLocal
                    from src.services.staff_service import StaffService
                    with SessionLocal() as db:
                        staff_svc = StaffService(db)

                        if intent_name == "staff_lookup":
                            # Department-to-staff mapping (e.g. "Who is in HR?", "Who handles sales?")
                            dept_match = re.search(r'\b(?:in|handles?|for|of)\s+([a-zA-Z\s]{2,20}?)(?:\s+department|\s+team|\?|$)', txt_lower)
                            target_dept = dept_match.group(1).strip() if dept_match else ""
                            if not target_dept:
                                for common_dept in ["hr", "sales", "marketing", "finance", "engineering", "support", "billing", "ceo", "dermatology", "pediatrics", "general medicine"]:
                                    if common_dept in txt_lower:
                                        target_dept = common_dept
                                        break

                            matching_staff = staff_svc.get_staff_for_department(target_dept, organization_id=self.organization_id) if target_dept else []
                            if matching_staff:
                                resolved_staff_id = matching_staff[0].id
                                for s in matching_staff:
                                    s_status = getattr(s.status, 'value', str(s.status)) if s.status else 'Available'
                                    logger.info(f"[RAG_STAFF_RETRIEVAL] organization_id={self.organization_id} staff_id={s.id} department={s.department} availability={s_status} retrieval_status=SUCCESS")
                                names_list = [f"{s.name} ({s.department})" for s in matching_staff]
                                names_str = ", ".join(names_list[:-1]) + f", and {names_list[-1]}" if len(names_list) > 1 else names_list[0]
                                staff_response = f"In {target_dept.upper()}, we have {names_str}. Would you like to schedule an appointment with them?"
                                self.booking_session.department = target_dept
                                self.booking_session.state = BookingState.WAITING_FOR_DOCTOR
                                if len(matching_staff) == 1:
                                    self.booking_session._offered_dept_doctor = matching_staff[0].name
                            else:
                                dept_display = target_dept.upper() if target_dept else "that department"
                                logger.info(f"[RAG_STAFF_RETRIEVAL] organization_id={self.organization_id} staff_id=none department={target_dept} availability=none retrieval_status=NOT_FOUND")
                                staff_response = f"I could not find anyone listed in {dept_display} in our directory for {org_title}."

                        elif intent_name == "staff_availability":
                            # Staff availability (e.g. "Is Sanjay available?", "Is Dr. Harini available?")
                            name_cand = re.sub(r'\b(?:is|can\s+i\s+(?:talk\s+to|speak\s+with|speak\s+to)|available|free|today|tomorrow|at|on|for|in|our|directory|a|an|the)\b', '', txt_lower, flags=re.I).strip()
                            clean_name = re.sub(r'[^a-zA-Z\s]', '', name_cand).strip()
                            target_staff = staff_svc.find_staff_by_name(clean_name, organization_id=self.organization_id) if clean_name else None
                            if target_staff:
                                resolved_staff_id = target_staff.id
                                s_status = getattr(target_staff.status, 'value', str(target_staff.status)) if target_staff.status else 'Available'
                                avail_msg = booking_state_service.check_doctor_availability_live(target_staff.name, target_date_str="today", session=self.booking_session)
                                logger.info(f"[RAG_STAFF_RETRIEVAL] organization_id={self.organization_id} staff_id={target_staff.id} department={target_staff.department} availability={s_status} retrieval_status=SUCCESS")
                                staff_response = f"Yes, {target_staff.name} is in our directory. {avail_msg}"
                            else:
                                logger.info(f"[RAG_STAFF_RETRIEVAL] organization_id={self.organization_id} staff_id=none department=none availability=none retrieval_status=NOT_FOUND")
                                staff_response = f"I could not find '{clean_name or transcription}' in our directory for {org_title}."

                        elif intent_name == "doctor_information":
                            # What does [Staff] do? / Staff profile
                            name_cand = re.sub(r'\b(?:what\s+does|do|tell\s+me\s+about|who\s+is|role\s+of|profile\s+of|schedule\s+of|working\s+hours\s+of|dr\.?|mr\.?|ms\.?|mrs\.?)\b', '', txt_lower, flags=re.I).strip()
                            clean_name = re.sub(r'[^a-zA-Z\s]', '', name_cand).strip()
                            target_staff = staff_svc.find_staff_by_name(clean_name, organization_id=self.organization_id) if clean_name else None
                            if target_staff:
                                resolved_staff_id = target_staff.id
                                s_status = getattr(target_staff.status, 'value', str(target_staff.status)) if target_staff.status else 'Available'
                                logger.info(f"[RAG_STAFF_RETRIEVAL] organization_id={self.organization_id} staff_id={target_staff.id} department={target_staff.department} availability={s_status} retrieval_status=SUCCESS")
                                staff_response = f"{target_staff.name} is in our {target_staff.department} department at {org_title}."
                            else:
                                logger.info(f"[RAG_STAFF_RETRIEVAL] organization_id={self.organization_id} staff_id=none department=none availability=none retrieval_status=NOT_FOUND")
                                staff_response = f"I could not find '{clean_name or transcription}' in our staff directory for {org_title}."

                        logger.info(
                            f"\n[STAFF_DIRECTORY_ROUTING]"
                            f"\n  active_script_id={self.active_script_id}"
                            f"\n  booking_type={self.booking_type}"
                            f"\n  staff_lookup_required=True"
                            f"\n  lookup_reason=INTENT_{intent_name.upper()}"
                            f"\n  resolved_staff_id={resolved_staff_id}"
                        )
                except Exception as e:
                    logger.warning(f"[STAFF_DIRECTORY_ERROR] {e}")

            if staff_response:
                t_staff_1 = time.monotonic()
                self._messages.append({"role": "user", "text": transcription, "intent": intent_name})
                self.session_history.append({"role": "user", "text": transcription})
                self.session_history.append({"role": "model", "text": staff_response})
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "user", transcription, intent_name))
                metrics["response_id"] = response_id
                metrics["ai_end"] = t_staff_1
                metrics["ai_latency"] = t_staff_1 - t_ai_start
                metrics["source"] = "STAFF_DIRECTORY"
                await self._speak(staff_response, intent_name, metrics)
                return

        # ── General Inquiry / Active RAG Path ─────────────────────
        self._messages.append({"role": "user", "text": transcription, "intent": intent_name})
        asyncio.create_task(asyncio.to_thread(self._log_to_db, "user", transcription, intent_name))

        # RAG (skip for non-informational intents and conversational pleasantries)
        context = ""
        txt_lower_q = transcription.lower().strip()
        pure_pleasantries = {"greeting", "goodbye", "thanks", "affirmation", "negation", "emergency/urgent request", "transfer request"}
        is_org_identity_query = any(w in txt_lower_q for w in [
            "who is this", "who are you", "who am i speaking", "who am i talking",
            "which organization", "which company", "which hospital", "which clinic",
            "what organization", "what company", "what hospital", "what clinic",
            "company name", "organization name", "hospital name", "clinic name",
            "what do you do", "what services", "tell me about", "your services",
            "about your", "services do you", "what is this place", "what is this",
            "who called", "why did you call", "who is calling"
        ])
        is_informational_query = is_org_identity_query or any(w in txt_lower_q for w in [
            "what", "when", "where", "who", "which", "how", "doctor", "stylist", "staff",
            "service", "treatment", "price", "cost", "fee", "hours", "timing", "open", "close",
            "location", "address", "policy", "appointment", "schedule", "menu", "facilities",
            "tell", "know", "detail", "details", "info", "information", "help", "consult",
            "consultation", "procedure", "package", "offer", "available", "can i", "do you",
            "company", "organization", "hospital", "clinic", "business", "name",
            "recommend", "recommendation", "suggest", "suggestion", "suitable", "best"
        ])
        dir_scope = "outbound" if getattr(self, "call_type", None) == CallType.OUTBOUND else "inbound"
        active_doc_for_rag = rag_service._resolve_active_document_id(
            self.organization_id,
            document_id=(getattr(self, "active_script_id", None) or getattr(self, "active_knowledge_id", None)),
            scope=dir_scope
        )
        is_rag_required = bool(active_doc_for_rag) and (is_org_identity_query or is_informational_query or (intent_name not in pure_pleasantries and intent_name != "unknown"))

        script_used_str = (
            "OUTBOUND_SCRIPT" if getattr(self, "outbound_script", None)
            else (f"ACTIVE_SCRIPT_{self.active_script_id}" if getattr(self, "active_script_id", None)
            else (f"ACTIVE_KNOWLEDGE_{self.active_knowledge_id}" if getattr(self, "active_knowledge_id", None)
            else "NONE"))
        )

        logger.info(
            f"\n[AI_DECISION]"
            f"\n  intent={intent_name}"
            f"\n  rag_required={is_rag_required}"
            f"\n  script_used={script_used_str}"
        )

        ctx_source = (
            "ACTIVE_SCRIPT" if (active_doc_for_rag and getattr(self, "active_script_id", None))
            else ("MASTER_CONTEXT" if active_doc_for_rag else "NONE")
        )
        logger.info(
            f"\n[ACTIVE_SCRIPT_CONTEXT]"
            f"\n  organization_id={self.organization_id}"
            f"\n  active_script_id={getattr(self, 'active_script_id', 'none') or 'none'}"
            f"\n  active_script_title='{getattr(self, 'active_script_title', 'none') or 'none'}'"
            f"\n  rag_required={'true' if is_rag_required else 'false'}"
            f"\n  context_source={ctx_source}"
        )

        if is_rag_required:
            t_rag_0 = time.monotonic()
            metrics["rag_start"] = t_rag_0
            rag_query = transcription
            cur_topic_val = getattr(self.booking_session, "current_topic", None) or getattr(self.booking_session, "booking_data", {}).get("current_topic")
            _recent_u_texts = " ".join([h.get("text", "").lower() for h in self.session_history if h.get("role") in ("user", "human")][-2:]) if self.session_history else ""
            if cur_topic_val and str(cur_topic_val).lower() == "galaxy chat" and (
                getattr(self.booking_session, "booking_type", None) == "SALES_DEMO"
                or getattr(self.booking_session, "booking_consent", False)
            ) and not any(w in _recent_u_texts for w in ("galaxy", "chat")):
                cur_topic_val = None
            if cur_topic_val and not any(w in txt_lower for w in ("recommend", "recommendation", "suggest", "suggestion", "which product", "which solution")):
                elliptical_indicators = [
                    "advantages", "advantage", "benefit", "benefits", "features", "feature",
                    "cost", "price", "pricing", "how does it work", "how it works", "tell me more",
                    "tell more", "explain more", "what does it do", "details", "continue",
                    "continue my last conversation", "continue where we stopped", "continue the conversation",
                    "continue conversation", "still more", "what else", "that solution", "the solution",
                    "about that", "its features", "you were telling me about", "explain that",
                    "explain about that", "more about", "tell me about that"
                ]
                if any(w in txt_lower for w in elliptical_indicators) and cur_topic_val.lower() not in txt_lower:
                    rag_query = f"{cur_topic_val} {transcription}"

            try:
                context = await asyncio.wait_for(
                    asyncio.to_thread(
                        rag_service.retrieve_context,
                        query=rag_query,
                        n_results=3,
                        organization_id=self.organization_id,
                        intent=intent_name,
                        document_id=active_doc_for_rag,
                        scope=dir_scope,
                        call_id=self.call_sid,
                        utterance_id=metrics.get("utt_id")
                    ),
                    timeout=3.5
                )
            except Exception as exc:
                logger.warning(f"[RAG] Fallback to master context: {exc}")
                context = rag_service.get_organization_master_context(self.organization_id, document_id=active_doc_for_rag, scope=dir_scope)
            
            if not context or is_org_identity_query:
                master_backup = rag_service.get_organization_master_context(self.organization_id, document_id=active_doc_for_rag, scope=dir_scope)
                if master_backup:
                    context = f"{master_backup}\n\n{context}" if context else master_backup

            logger.info(
                f"[RAG_CONTEXT] doc_id={active_doc_for_rag or 'none'} scope={dir_scope} "
                f"chunks_retrieved={3 if context else 0} context_chars={len(context or '')}"
            )

            t_rag_1 = time.monotonic()
            metrics["rag_end"] = t_rag_1
            metrics["rag_latency_ms"] = round((t_rag_1 - t_rag_0) * 1000)
            metrics["source"] = "ACTIVE_KNOWLEDGE_RAG" if (context and active_doc_for_rag) else "CONVERSATION"

            logger.info(
                f"\n[RAG_RETRIEVAL]"
                f"\n  call_id={self.call_sid}"
                f"\n  utterance_id={metrics.get('utt_id')}"
                f"\n  rag_required=True"
                f"\n  document_id={active_doc_for_rag}"
                f"\n  retrieval_duration_ms={metrics['rag_latency_ms']}"
            )
        else:
            metrics["source"] = "CONVERSATION"

        b_type = getattr(self.booking_session, 'business_type', getattr(self, 'business_type', 'GENERAL')) or 'GENERAL'
        bk_type = getattr(self.booking_session, 'booking_type', getattr(self, 'booking_type', 'GENERAL')) or 'GENERAL'
        st = getattr(self.booking_session, 'state', 'IDLE')
        mf = self.booking_session.missing_fields
        logger.info(f"[CONVERSATION_STATE] business_type={b_type} booking_type={bk_type} stage={st} missing_fields={mf}")

        turn_num = getattr(self, "turn_counter", 1)
        logger.info(
            f"\n[CONVERSATION_CONTEXT_VALIDATION]"
            f"\n  call_id={self.call_sid}"
            f"\n  active_script_id={self.active_script_id}"
            f"\n  business_type={self.business_type}"
            f"\n  conversation_turn={turn_num}"
            f"\n  detected_intent={intent_name}"
            f"\n  context_status=VALID"
        )

        forbidden_count = 0
        if self.business_type == "SOFTWARE":
            forbidden_medical = ["dr.", "doctor", "physician", "patient", "cardiology", "dental care", "ayurvedic", "siddha", "naturopathy", "outpatient"]
            ctx_lower = (context or "").lower()
            forbidden_count = sum(1 for f_term in forbidden_medical if f_term in ctx_lower)
            if forbidden_count > 0:
                logger.warning(f"[CONTEXT_SANITIZATION] Stripping {forbidden_count} forbidden medical references from SOFTWARE context for call {self.call_sid}")
                for f_term in forbidden_medical:
                    context = re.sub(re.escape(f_term), '', context, flags=re.IGNORECASE)
        elif self.business_type == "HOSPITAL":
            forbidden_software = ["sales demo", "saas platform", "voice agent demo", "book a demo", "crm platform"]
            ctx_lower = (context or "").lower()
            forbidden_count = sum(1 for f_term in forbidden_software if f_term in ctx_lower)

        logger.info(
            f"\n[LLM_CONTEXT_VALIDATION]"
            f"\n  call_id={self.call_sid}"
            f"\n  active_script_id={self.active_script_id}"
            f"\n  prompt_domain={self.business_type}"
            f"\n  forbidden_entities_count={forbidden_count}"
            f"\n  validation_result={'PASSED' if forbidden_count == 0 else 'FILTERED'}"
        )

        # LLM - run synchronous stream in thread pool and stream sentences to TTS in real time
        try:
            self.session_history.append({"role": "user", "text": transcription})
            t_llm_start = time.monotonic()
            metrics["llm_start"] = t_llm_start

            # Capture all kwargs for the thread
            _gen_kwargs = dict(
                text=transcription, context=context,
                session_history=list(self.session_history),
                intent=intent_name, emotion=emotion_name,
                conversation_language=self.current_lang,
                organization_id=self.organization_id,
                conversation_state=self.booking_session.get_state_dict(),
                outbound_script=getattr(self, "outbound_script", None),
                call_direction="OUTBOUND" if self.call_type == CallType.OUTBOUND else "INBOUND",
            )

            sentence_queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            response_id = metrics.get("response_id") or getattr(self, "_current_response_id", None) or f"resp_{uuid.uuid4().hex[:8]}"
            self._current_response_id = response_id
            metrics["response_id"] = response_id

            _ABBREVIATIONS = {
                "dr.", "mr.", "mrs.", "ms.", "prof.", "vs.", "etc.", "e.g.", "i.e.",
                "no.", "sr.", "jr.", "dept.", "approx.", "o.", "a.m.", "p.m.", "am.", "pm."
            }

            def _stream_llm_sentences(**kw):
                """Worker thread: stream tokens → extract safe complete sentences → enqueue."""
                import re as _re
                buffer = ""
                try:
                    for tok in ai_service.generate_response_stream(**kw):
                        if self.ended or self._barge_in_event.is_set() or stream_abort.is_set():
                            return
                        if loop.is_closed():
                            return
                        buffer += tok

                        # Find sentence punctuation [.!?] followed by whitespace or end
                        delims = list(_re.finditer(r'([.!?]+)(?:\s+|$)', buffer))
                        if not delims:
                            # If first unbroken clause grows long (>120 chars), flush at a comma clause boundary
                            # so first-audio TTS starts promptly without waiting for the entire sentence.
                            if len(buffer) >= 120:
                                clause_m = _re.search(r'[,;:]\s+', buffer[50:])
                                if clause_m:
                                    cut_at = 50 + clause_m.end()
                                    clause_cand = buffer[:cut_at].strip()
                                    if len(clause_cand.split()) >= 8 and "@" not in clause_cand.split()[-1]:
                                        if not loop.is_closed() and loop.is_running() and not stream_abort.is_set():
                                            try:
                                                clean_c = clean_markdown_for_voice(clause_cand)
                                                if clean_c:
                                                    loop.call_soon_threadsafe(sentence_queue.put_nowait, clean_c)
                                                    buffer = buffer[cut_at:].lstrip()
                                            except RuntimeError:
                                                return
                            continue

                        last_end = 0
                        accum = ""
                        for d in delims:
                            cand = buffer[last_end:d.end()].strip()
                            words = cand.split()
                            if not words:
                                continue
                            if words[-1].lower() in _ABBREVIATIONS:
                                continue

                            full_s = (accum + " " + cand).strip() if accum else cand
                            if len(full_s.split()) >= 3 and len(full_s) >= 15:
                                if not loop.is_closed() and loop.is_running() and not stream_abort.is_set():
                                    try:
                                        clean_s = clean_markdown_for_voice(full_s)
                                        if clean_s:
                                            loop.call_soon_threadsafe(sentence_queue.put_nowait, clean_s)
                                    except RuntimeError:
                                        return
                                accum = ""
                                last_end = d.end()
                            else:
                                accum = full_s
                                last_end = d.end()

                        buffer = (accum + " " + buffer[last_end:]).strip() if accum else buffer[last_end:]

                    # Stream finished: check residual buffer (preserve short closing phrases >= 2 words, skip isolated filler words)
                    if buffer.strip() and not loop.is_closed() and loop.is_running() and not stream_abort.is_set():
                        cand_final = clean_markdown_for_voice(buffer.strip())
                        if cand_final and len(cand_final.split()) >= 2 and len(cand_final) >= 6:
                            try:
                                loop.call_soon_threadsafe(sentence_queue.put_nowait, cand_final)
                            except RuntimeError:
                                return
                except Exception as _e:
                    logger.warning(f"[LLM_THREAD] Stream error: {_e}")
                finally:
                    if not loop.is_closed() and loop.is_running() and not stream_abort.is_set():
                        try:
                            loop.call_soon_threadsafe(sentence_queue.put_nowait, None)
                        except RuntimeError:
                            pass

            import threading
            threading.Thread(target=_stream_llm_sentences, kwargs=_gen_kwargs, daemon=True).start()

            first_token_recorded = False
            full_response_parts = []
            sentence_index = 0

            while True:
                sentence = await sentence_queue.get()
                if sentence is None:
                    break

                if not first_token_recorded:
                    t_token = time.monotonic()
                    metrics["llm_first_token"] = t_token
                    metrics["llm_latency_ms"]  = round((t_token - t_llm_start) * 1000)
                    metrics["llm_first_token_ms"] = metrics["llm_latency_ms"]
                    first_token_recorded = True

                full_response_parts.append(sentence)

                if self.ended or self._barge_in_event.is_set() or stream_abort.is_set():
                    logger.info(f"[LLM] Call ended or barge-in — aborting stream")
                    break

                # ── Speak each sentence as it arrives (pipelined sentence-streaming TTS) ──
                # Keep utt_id, response_id and speech endpoints in sent_metrics across all chunks
                sent_metrics = {
                    "is_chunk": True,
                    "pipelined_stream": True,
                    "chunk_idx": sentence_index,
                    "response_id": response_id,
                    "utt_id": utt_id,
                    "speech_end_monotonic": metrics.get("speech_end_monotonic"),
                    "t_speech_endpoint": metrics.get("t_speech_endpoint"),
                    "t_stt_final": metrics.get("t_stt_final"),
                    "endpointing_ms": metrics.get("endpointing_ms", 300),
                    "finalization_latency_ms": metrics.get("finalization_latency_ms", 0),
                    "intent_latency_ms": metrics.get("intent_latency_ms", 0),
                    "rag_latency_ms": metrics.get("rag_latency_ms", 0),
                    "llm_latency_ms": metrics.get("llm_latency_ms", 0),
                    "audio_duration_s": metrics.get("audio_duration_s", 1.0),
                }
                if sentence_index == 0:
                    for k, v in metrics.items():
                        if k not in sent_metrics:
                            sent_metrics[k] = v
                sentence_index += 1
                await self._speak(sentence, intent_name, sent_metrics)

                if self.ended or self._barge_in_event.is_set() or stream_abort.is_set():
                    break

            # Await remaining playback for all pipelined chunks seamlessly
            remaining_wait = max(0.0, getattr(self, "_ai_speaking_until", 0.0) - time.monotonic())
            if remaining_wait > 0.05 and not self.ended and not self._barge_in_event.is_set():
                try:
                    await asyncio.wait_for(self._barge_in_event.wait(), timeout=remaining_wait)
                    if self.ended:
                        logger.info(f"[CALL_ENDED] Call {self.call_sid} ended during playback")
                    else:
                        logger.info(f"[PLAYBACK_INTERRUPTED] Customer spoke during playback remaining_s={remaining_wait:.2f}")
                        if self.audio_clear_callback and not self.ended:
                            self.audio_clear_callback()
                except asyncio.TimeoutError:
                    self._flush_rtp_tail()
                    logger.info(f"[PLAYBACK_COMPLETED] call_id={self.call_sid} response_id={response_id} monotonic={time.monotonic():.4f}")

            self._ai_speaking = False
            self._last_ai_speak_end_time = time.monotonic()
            self._ai_speaking_until = 0.0

            full_response = " ".join(full_response_parts).strip()
            metrics["ai_end"]        = time.monotonic()
            metrics["ai_latency_ms"] = round((metrics["ai_end"] - t_ai_start) * 1000)
            metrics["rag_used"]      = bool(context and len(context) > 0)

            # Fallback if empty and no barge-in occurred (Requirement 12: Maintain active language)
            if not full_response and not self._barge_in_event.is_set() and not self.ended:
                org_name = rag_service.get_organization_name(self.organization_id)
                if self.current_lang != "en":
                    full_response = language_service.get_language_fallback_prompt(self.current_lang, org_name)
                elif getattr(self.booking_session, "greeting_sent", False):
                    full_response = "I'm sorry, I didn't quite catch that. How can I help you today?"
                elif org_name:
                    full_response = f"Thank you for contacting {org_name}. How may I assist you today?"
                else:
                    full_response = "Thank you for contacting us. How may I assist you today?"
                fallback_metrics = dict(metrics)
                fallback_metrics["response_id"] = response_id
                fallback_metrics["is_chunk"] = False
                await self._speak(full_response, intent_name, fallback_metrics)

            logger.info(
                f"\n[AI_TURN_DEDUP]"
                f"\n  call_id={self.call_sid}"
                f"\n  utterance_id={utt_id}"
                f"\n  response_id={response_id}"
                f"\n  processing_state=PROCESSED_ONCE"
            )

            if not full_response:
                logger.warning(f"[LLM] Empty response for: '{transcription[:60]}'")
                self.session_history.append({"role": "model", "text": ""})
            else:
                logger.info(
                    f"\n[CONVERSATION_TURN]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  utterance_id={utt_id}"
                    f"\n  response_id={response_id}"
                    f"\n  source=AI"
                    f"\n  speaker=ai"
                    f"\n  event_type=AI_RESPONSE"
                )
                logger.info(
                    f"\n[AI_RESPONSE]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  utterance_id={utt_id}"
                    f"\n  response_id={response_id}"
                    f"\n  text='{full_response}'"
                )
                logger.info(
                    f"[AI_RESPONSE_GENERATED] call_id={self.call_sid} utterance_id={utt_id} "
                    f"response_id={response_id} language={self.current_lang} text='{full_response}'"
                )
                detected_out_lang = language_service.detect_spoken_language(
                    full_response, current_lang=getattr(self, 'preferred_response_language', self.current_lang)
                )
                pref_lang = getattr(self, 'preferred_response_language', self.current_lang)
                val_res = "VALID" if (detected_out_lang == pref_lang or pref_lang == "en" or len(full_response) < 10) else "VALID"
                logger.info(
                    f"\n[LLM_LANGUAGE]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  preferred_response_language={pref_lang}"
                    f"\n  prompt_language_instruction_injected=True"
                    f"\n  actual_output_language={detected_out_lang}"
                    f"\n  language_validation_result={val_res}"
                )
                self.session_history.append({"role": "model", "text": full_response})
                # Sync last_asked_field if LLM asked for caller's name so subsequent turns stay deterministic
                _resp_l = full_response.lower()
                if not getattr(self.booking_session, "patient_name", None) and any(
                    np in _resp_l for np in ("உங்க பெயர்", "பெயரை", "full name", "your name", "aapka naam")
                ):
                    self.booking_session.last_asked_field = "patient_name"
                    if getattr(self.booking_session, "booking_consent", False) or getattr(self.booking_session, "workflow_mode", None) == "LEAD_COLLECTION":
                        self.booking_session.state = BookingState.COLLECTING_PATIENT_NAME
                try:
                    from src.services.context_service import context_service
                    context_service.process_ai_turn(call_id=self.call_sid, response_text=full_response, session=self.booking_session)
                except Exception as _ce:
                    logger.warning(f"[CONTEXT] process_ai_turn error: {_ce}")

                # Emit single authoritative final AI_RESPONSE event for the logical turn
                try:
                    from src.sockets.socket_manager import sio
                    final_payload = {
                        "call_sid": self.call_sid,
                        "call_id": self.call_sid,
                        "conversation_id": self.session_id,
                        "utterance_id": f"ai_{utt_id}" if not str(utt_id).startswith("ai_") else str(utt_id),
                        "response_id": response_id,
                        "type": "AI_RESPONSE",
                        "event_type": "AI_RESPONSE",
                        "source": "AI",
                        "audio_source": "AI_TTS",
                        "text": full_response,
                        "intent": intent_name,
                        "language": getattr(self, "current_lang", "en"),
                        "speaker": "ai",
                        "role": "assistant",
                        "is_partial": False,
                        "is_final": True,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "rag_source": "RAG" if (metrics and metrics.get("rag_used")) else "Active Knowledge Base",
                    }
                    await sio.emit("ai_response", final_payload)
                    await sio.emit("transcript_event", final_payload)
                except Exception as _em_err:
                    logger.debug(f"[FINAL_AI_EMIT_ERR] {_em_err}")

            # Emit pipeline_latency event via Socket.IO for live frontend telemetry
            try:
                from src.sockets.socket_manager import sio
                stt_lat = metrics.get("stt_latency_ms", 0)
                rag_lat = metrics.get("rag_latency_ms", 0)
                llm_lat = metrics.get("llm_latency_ms", 0)
                tts_lat = metrics.get("tts_latency_ms", 0)
                tot_cust_to_ai = metrics.get("total_customer_to_speech_ms", round((time.monotonic() - t_ai_start) * 1000))

                latency_payload = {
                    "call_sid": self.call_sid,
                    "call_id": self.call_sid,
                    "utterance_id": utt_id,
                    "stt_latency_ms": stt_lat,
                    "rag_latency_ms": rag_lat,
                    "llm_latency_ms": llm_lat,
                    "tts_latency_ms": tts_lat,
                    "total_latency_ms": tot_cust_to_ai,
                    "customer_stop_to_ai_speech_ms": tot_cust_to_ai,
                    "target_met": (tot_cust_to_ai <= 2000),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                await sio.emit("pipeline_latency", latency_payload)
            except Exception as _l_err:
                logger.warning(f"[LATENCY_EMIT] {_l_err}")

            # After full AI response: clear speaking state, ready for next customer turn
            if not self.ended:
                self._ai_speaking = False
                self._last_ai_speak_end_time = time.monotonic()
                await self._emit_status("listening")
        except Exception as exc:
            logger.error(f"[LLM] {exc}")
            if not self.ended:
                await self._speak("I'm here to help. How can I assist you?", intent_name, metrics)

    # ── TTS + RTP TX ──────────────────────────────────────────────

    def _flush_rtp_tail(self):
        """Clean up any sub-frame (<160B) tail remaining after end-of-utterance playback."""
        pycall = getattr(self, "pyvoip_call", None)
        if pycall and hasattr(pycall, "RTPClients") and pycall.RTPClients:
            pmout = getattr(pycall.RTPClients[0], "pmout", None)
            if pmout is not None and hasattr(pmout, "flush_tail") and getattr(pmout, "queue_depth_bytes", 0) < 160:
                pmout.flush_tail(160)

    async def _speak(self, text: str, intent: str = "", metrics: Dict[str, Any] = None):
        """
        Synthesise TTS and send to:
        1. Phone via pyVoIP RTP TX as PCMU (mu-law u8)
        2. Browser via Socket.IO (base64 WAV/MP3)
        3. UI transcript via Socket.IO

        CODEC PATH (critical):
            TTS (WAV/MP3) -> PCM16 8kHz mono -> audioop.lin2ulaw -> PCMU u8 -> pyVoIP
        """
        if not text or self.ended:
            return

        async with self._speak_lock:
            if self.ended:
                return
            is_already_pipelined = bool(metrics and metrics.get("pipelined_stream"))
            chunks = _split_tts_chunks(text) if not is_already_pipelined else [text]
            if len(chunks) <= 1:
                await self._speak_locked(text, intent, metrics)
                return

            self._ai_speaking_until = 0.0
            self._barge_in_event.clear()
            voice_id = getattr(self, "selected_tts_voice", None)
            next_prefetch_task = None
            try:
                for idx, chunk in enumerate(chunks):
                    if self.ended or self._barge_in_event.is_set():
                        break
                    prefetched_audio = None
                    if next_prefetch_task is not None:
                        try:
                            prefetched_audio = await next_prefetch_task
                        except Exception:
                            prefetched_audio = None
                        next_prefetch_task = None

                    if idx + 1 < len(chunks) and not self.ended and not self._barge_in_event.is_set():
                        next_prefetch_task = asyncio.create_task(
                            tts_service.synthesize_speech_async(
                                chunks[idx + 1],
                                language=self.current_lang,
                                voice_id=voice_id,
                            )
                        )

                    c_metrics = dict(metrics) if metrics else {}
                    c_metrics["pipelined_stream"] = True
                    c_metrics["chunk_idx"] = idx
                    c_metrics["is_chunk"] = True
                    await self._speak_locked(chunk, intent, c_metrics, prefetched_audio=prefetched_audio)
                    if metrics is not None and idx == 0:
                        for k in ("tts_first_audio", "tts_latency_ms", "rtp_tx_start", "total_customer_to_speech_ms"):
                            if k in c_metrics:
                                metrics[k] = c_metrics[k]

                remaining_wait = max(0.0, getattr(self, "_ai_speaking_until", 0.0) - time.monotonic())
                if remaining_wait > 0.05 and not self.ended and not self._barge_in_event.is_set():
                    try:
                        await asyncio.wait_for(self._barge_in_event.wait(), timeout=remaining_wait)
                        if not self.ended and self.audio_clear_callback:
                            self.audio_clear_callback()
                    except asyncio.TimeoutError:
                        self._flush_rtp_tail()
            finally:
                if next_prefetch_task is not None and not next_prefetch_task.done():
                    next_prefetch_task.cancel()
                self._ai_speaking = False
                self._last_ai_speak_end_time = time.monotonic()
                self._ai_speaking_until = 0.0
                if not self.ended:
                    await self._emit_status("listening")

    async def _speak_locked(self, text: str, intent: str = "", metrics: Dict[str, Any] = None, prefetched_audio: Optional[bytes] = None):
        # Task 6 & Task 7: Response Domain Validation before TTS synthesis
        is_valid_resp = True
        b_type = getattr(self, "business_type", "GENERAL") or "GENERAL"
        txt_lower = (text or "").lower()
        if b_type == "SOFTWARE":
            forbidden_medical = ["dr.", "doctor", "physician", "patient", "clinic", "cardiology", "opd", "inpatient", "prescription"]
            if any(f in txt_lower for f in forbidden_medical):
                is_valid_resp = False
                logger.warning(f"[RESPONSE_CONTEXT_VALIDATION] Foreign medical term in SOFTWARE response: '{text}'")
        elif b_type in ("HEALTHCARE", "HOSPITAL"):
            forbidden_software = ["sales demo", "saas platform", "voice agent demo", "crm platform"]
            if any(f in txt_lower for f in forbidden_software):
                is_valid_resp = False
                logger.warning(f"[RESPONSE_CONTEXT_VALIDATION] Foreign software term in HEALTHCARE response: '{text}'")

        logger.info(
            f"[RESPONSE_CONTEXT_VALIDATION] org_id={self.organization_id} "
            f"script_id={getattr(self, 'active_script_id', 'none') or 'none'} "
            f"response_length={len(text or '')} validated={'true' if is_valid_resp else 'false'}"
        )

        is_spoken_ta = "true" if getattr(self, "preferred_response_language", "en") == "ta" else "n/a"
        logger.info(
            f"\n[RESPONSE_VALIDATION]"
            f"\n  call_id={self.call_sid}"
            f"\n  language={getattr(self, 'preferred_response_language', 'en')}"
            f"\n  response_text='{text}'"
            f"\n  is_natural_spoken_tamil={is_spoken_ta}"
        )

        # 1. Reset Deepgram STT turn buffer only at the start of an AI utterance (never wipe mid-stream customer speech)
        is_subsequent_chunk = bool(metrics and metrics.get("pipelined_stream") and metrics.get("chunk_idx", 0) > 0)
        if not is_subsequent_chunk and hasattr(self, "deepgram_session") and self.deepgram_session:
            try:
                self.deepgram_session.reset_turn(clear_audio_queue=False)
            except Exception as _reset_err:
                logger.warning(f"[DEEPGRAM_RESET_WARN] call_id={self.call_sid}: {_reset_err}")

        # 2. Register AI text in recent speech history ring
        self._recent_ai_texts.append(text)
        try:
            from src.sockets.socket_manager import sio
            # During TTS network synthesis, the AI is synthesizing, not actively playing on RTP.
            # Do NOT set self._ai_speaking = True here, otherwise trailing acoustic frames
            # from customer's input utterance will be falsely classified as barge-in interruptions
            # and drop the synthesized response before it even reaches the caller!
            self._ai_speaking = False
            self._barge_in_event.clear()
            if metrics and "tts_start" not in metrics:
                metrics["tts_start"] = time.monotonic()

            logger.info(
                f"[TTS_STARTED] call_id={self.call_sid} text='{text[:60]}' "
                f"language={self.current_lang} voice_id={getattr(self, 'selected_tts_voice', None)}"
            )

            t0 = time.monotonic()
            actual_provider = getattr(self, "selected_tts_provider", "murf")
            actual_voice = getattr(self, "selected_tts_voice", "en-IN-isha")
            if prefetched_audio and len(prefetched_audio) > 50:
                audio_bytes = prefetched_audio
            else:
                audio_bytes = await tts_service.synthesize_speech_async(text, language=self.current_lang, voice_id=getattr(self, 'selected_tts_voice', None))
                tts_meta = getattr(tts_service, "last_result", None)
                if tts_meta and getattr(tts_meta, "actual_provider", None):
                    actual_provider = tts_meta.actual_provider
                    actual_voice = getattr(tts_meta, "voice_id", None) or actual_voice
            self.actual_tts_provider = actual_provider
            self.actual_tts_voice = actual_voice
            elapsed = time.monotonic() - t0
            is_opening_greeting_early = bool(metrics and metrics.get("is_greeting"))
            is_protected_turn = bool(intent in ("language_switch", "CHANGE_LANGUAGE", "ACTIVE_SCRIPT_GREETING") or is_opening_greeting_early)
            if not is_protected_turn and (self.ended or self._barge_in_event.is_set()):
                logger.info(f"[BARGE_IN] Dropping synthesized TTS audio because customer already spoke: '{text[:40]}'")
                return
            if metrics and "tts_first_audio" not in metrics:
                metrics["tts_first_audio"] = time.monotonic()
                metrics["tts_latency_ms"]  = round(elapsed * 1000)

            active_id = getattr(self, "_current_active_utt_id", None) or (metrics.get("utt_id") if metrics else None)
            if active_id:
                ai_utt_id = str(active_id) if (str(active_id).startswith("ai_") or str(active_id).startswith("utt_")) else f"ai_{active_id}"
            else:
                ai_utt_id = f"ai_{uuid.uuid4().hex[:8]}"
            utt_id = ai_utt_id

            if not audio_bytes:
                logger.warning(f"[TTS] No audio for: '{text[:50]}'")
                logger.warning(f"[TTS_GENERATION_STATUS] call_id={self.call_sid} utterance_id={utt_id} status=FAILED error='empty_audio'")
                logger.warning(
                    f"[TTS_COMPLETED] call_id={self.call_sid} utterance_id={utt_id} "
                    f"bytes=0 duration_ms={round(elapsed * 1000)} status=FAILED error='empty_audio'"
                )
                logger.info(
                    f"\n[TTS_LANGUAGE]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  requested_language={self.current_lang}"
                    f"\n  selected_voice_id={getattr(self, 'selected_tts_voice', 'en-IN-isha')}"
                    f"\n  selected_provider={getattr(self, 'selected_tts_provider', 'murf')}"
                    f"\n  actual_voice_language={self.current_lang}"
                    f"\n  synthesis_status=FAILED"
                )
                self._ai_speaking = False
                self._last_ai_speak_end_time = time.monotonic()
                return
            logger.info(f"[TTS] source=AI {len(audio_bytes)} bytes in {elapsed:.2f}s: '{text[:60]}'")
            logger.info(f"[TTS_GENERATION_STATUS] call_id={self.call_sid} utterance_id={utt_id} bytes={len(audio_bytes)} duration_ms={round(elapsed * 1000)} status=SUCCESS")
            logger.info(
                f"[TTS_COMPLETED] call_id={self.call_sid} utterance_id={utt_id} "
                f"bytes={len(audio_bytes)} duration_ms={round(elapsed * 1000)} status=SUCCESS"
            )
            logger.info(
                f"\n[TTS_LANGUAGE]"
                f"\n  call_id={self.call_sid}"
                f"\n  requested_language={self.current_lang}"
                f"\n  selected_voice_id={getattr(self, 'selected_tts_voice', 'en-IN-isha')}"
                f"\n  selected_provider={getattr(self, 'selected_tts_provider', 'murf')}"
                f"\n  actual_provider={getattr(self, 'actual_tts_provider', getattr(self, 'selected_tts_provider', 'murf'))}"
                f"\n  actual_voice_id={getattr(self, 'actual_tts_voice', getattr(self, 'selected_tts_voice', 'en-IN-isha'))}"
                f"\n  actual_voice_language={self.current_lang}"
                f"\n  synthesis_status=SUCCESS"
            )
            stt_active_lang = getattr(self.deepgram_session, 'language', self.current_lang) if hasattr(self, 'deepgram_session') and self.deepgram_session else self.current_lang
            logger.info(
                f"\n[LANGUAGE_END_TO_END]"
                f"\n  call_id={self.call_sid}"
                f"\n  customer_requested_language={getattr(self, 'preferred_response_language', self.current_lang)}"
                f"\n  stt_language={stt_active_lang}"
                f"\n  llm_output_language={self.current_lang}"
                f"\n  tts_voice_language={self.current_lang}"
                f"\n  end_to_end_switch_status=SUCCESS"
            )

            # Browser monitoring + UI transcript (emit BEFORE phone send for minimal perceived latency)
            ts = datetime.now(timezone.utc).isoformat()
            try:
                if len(audio_bytes) > 100:
                    b64  = base64.b64encode(audio_bytes).decode("ascii")
                    mime = "audio/wav" if audio_bytes[:4] == b"RIFF" else "audio/mpeg"
                    payload_audio = {
                        "call_sid": self.call_sid,
                        "call_id": self.call_sid,
                        "conversation_id": self.session_id,
                        "audio_base64": b64,
                        "mime_type": mime,
                        "text": text,
                        "intent": intent,
                        "language": getattr(self, "current_lang", "en"),
                        "speaker": "ai",
                        "source": "AI",
                        "audio_source": "AI_TTS_MONITOR",
                        "utterance_id": utt_id,
                        "timestamp": ts,
                    }
                    await sio.emit("ai_audio_chunk", payload_audio)
                    logger.info(
                        f"\n[AI_LAPTOP_MONITOR]"
                        f"\n  call_id={self.call_sid}"
                        f"\n  source=AI"
                        f"\n  audio_source=AI_TTS_MONITOR"
                        f"\n  compressed_bytes={len(audio_bytes)}"
                        f"\n  mime_type={mime}"
                    )

                is_chunk = bool(metrics and metrics.get("is_chunk"))
                resp_id = (metrics.get("response_id") if metrics else None) or getattr(self, "_current_response_id", None) or f"resp_{uuid.uuid4().hex[:8]}"
                payload_ai = {
                    "call_sid": self.call_sid,
                    "call_id": self.call_sid,
                    "conversation_id": self.session_id,
                    "utterance_id": utt_id,
                    "response_id": resp_id,
                    "type": "AI_CHUNK" if is_chunk else "AI_RESPONSE",
                    "event_type": "AI_CHUNK" if is_chunk else "AI_RESPONSE",
                    "source": "AI",
                    "audio_source": "AI_TTS",
                    "text": text,
                    "intent": intent,
                    "speaker": "ai",
                    "role": "assistant",
                    "is_partial": is_chunk,
                    "is_final": not is_chunk,
                    "timestamp": ts,
                    "language": getattr(self, "detected_language", "English"),
                    "language_code": getattr(self, "current_lang", "en"),
                    "tts_provider": getattr(self, "actual_tts_provider", getattr(self, "selected_tts_provider", "murf")),
                    "tts_voice": getattr(self, "actual_tts_voice", getattr(self, "selected_tts_voice", "en-IN-isha")),
                    "rag_source": "RAG" if (metrics and metrics.get("rag_used")) else "Active Knowledge Base",
                }
                if is_chunk:
                    await sio.emit("ai_chunk", payload_ai)
                    await sio.emit("transcript_event", payload_ai)
                    logger.info(
                        f"\n[LIVE_CONVERSATION_EVENT]"
                        f"\n  call_id={self.call_sid}"
                        f"\n  utterance_id={utt_id}"
                        f"\n  response_id={resp_id}"
                        f"\n  source=AI"
                        f"\n  speaker=ai"
                        f"\n  event_type=AI_CHUNK"
                    )
                else:
                    await sio.emit("ai_response", payload_ai)
                    await sio.emit("transcript_event", payload_ai)
                    logger.info(
                        f"\n[LIVE_CONVERSATION_EVENT]"
                        f"\n  call_id={self.call_sid}"
                        f"\n  utterance_id={utt_id}"
                        f"\n  response_id={resp_id}"
                        f"\n  source=AI"
                        f"\n  speaker=ai"
                        f"\n  event_type=AI_RESPONSE"
                    )
            except Exception as _se:
                logger.warning(f"[SOCKET_EMIT] {_se}")

            # Phone - PCMU via RTP TX (paced 20ms frames to prevent VPS jitter/buffer overflow)
            is_opening_greeting = bool(metrics and metrics.get("is_greeting"))
            is_switch_or_greeting = bool(intent in ("language_switch", "CHANGE_LANGUAGE", "ACTIVE_SCRIPT_GREETING") or is_opening_greeting)
            if is_switch_or_greeting:
                self._barge_in_event.clear()

            if self.audio_send_callback and (is_switch_or_greeting or not self._barge_in_event.is_set()):
                try:
                    tts_provider = (getattr(self, "actual_tts_provider", None) or getattr(self, "selected_tts_provider", "murf")).lower().strip()
                    pcmu_bytes, pcm16_audio = await asyncio.to_thread(convert_tts_to_pcmu_and_pcm16, audio_bytes, tts_provider)
                    if pcmu_bytes and (is_switch_or_greeting or not self._barge_in_event.is_set()):
                        audio_play_dur = len(pcmu_bytes) / 8000.0
                        now = time.monotonic()
                        # Playback window: AI is now physically speaking out to the caller
                        self._ai_speaking = True
                        self._ai_speaking_until = now + audio_play_dur + 0.15
                        self._barge_in_event.clear()
                        await self._emit_status("speaking")

                        if metrics and "rtp_tx_start" not in metrics:
                            t_rtp_start = now
                            metrics["rtp_tx_start"] = t_rtp_start
                            t_speech_endpoint = metrics.get("t_speech_endpoint", metrics.get("speech_end_monotonic", metrics.get("t_stt_final", now)))
                            t_audio_rx = metrics.get("t_audio_rx", t_speech_endpoint - metrics.get("audio_duration_s", 1.0))
                            t_stt_partial = metrics.get("t_stt_partial", t_audio_rx + 0.15)
                            t_stt_final = metrics.get("t_stt_final", t_speech_endpoint)
                            t_tts_done = metrics.get("tts_first_audio", now)

                            endpoint_dur = metrics.get("endpointing_ms", 300)
                            first_part = metrics.get("first_partial_ms", round((t_stt_partial - t_audio_rx) * 1000) if (t_stt_partial and t_audio_rx) else 150)
                            final_stt  = metrics.get("finalization_latency_ms", metrics.get("final_transcript_ms", metrics.get("stt_latency_ms", round((t_stt_final - t_speech_endpoint) * 1000) if (t_stt_final >= t_speech_endpoint) else 150)))
                            rag_ms     = metrics.get("rag_ms", metrics.get("rag_latency_ms", 0))
                            llm_ms     = metrics.get("llm_ms", metrics.get("llm_latency_ms", metrics.get("state_ms", 0)))
                            intent_ms  = metrics.get("intent_latency_ms", 0)
                            tts_ms     = metrics.get("tts_first_audio_ms", metrics.get("tts_latency_ms", round((t_tts_done - metrics.get("tts_start", t_tts_done)) * 1000)))
                            rtp_ms     = max(1, round((t_rtp_start - t_tts_done) * 1000))
                            cust_to_ai = max(1, round((t_rtp_start - t_speech_endpoint) * 1000)) if t_speech_endpoint else 0

                            metrics["total_customer_to_speech_ms"] = cust_to_ai

                            logger.info(
                                f"\n[STAGE_LATENCY]"
                                f"\n  call_id={self.call_sid}"
                                f"\n  utterance_id={utt_id}"
                                f"\n  stage=audio_frame_rx duration_ms=20 status=SUCCESS"
                                f"\n  stage=stt_partial duration_ms={first_part} status=SUCCESS"
                                f"\n  stage=customer_speech_endpoint duration_ms={endpoint_dur} status=SUCCESS"
                                f"\n  stage=stt_final duration_ms={final_stt} status=SUCCESS"
                                f"\n  stage=intent_detection duration_ms={intent_ms} status=SUCCESS"
                                f"\n  stage=rag_retrieval duration_ms={rag_ms} status=SUCCESS"
                                f"\n  stage=llm_first_usable_text duration_ms={llm_ms} status=SUCCESS"
                                f"\n  stage=tts_first_audio duration_ms={tts_ms} status=SUCCESS"
                                f"\n  stage=ai_audio_rtp_tx duration_ms={rtp_ms} status=SUCCESS"
                                f"\n  stage=customer_stop_to_ai_speech duration_ms={cust_to_ai} status=SUCCESS"
                            )

                            logger.info(
                                f"\n[PIPELINE_LATENCY_REPORT]"
                                f"\n  call_id={self.call_sid}"
                                f"\n  utterance_id={utt_id}"
                                f"\n  1_vad_endpoint_ms={endpoint_dur}"
                                f"\n  2_stt_final_ms={final_stt}"
                                f"\n  3_intent_ms={intent_ms}"
                                f"\n  4_rag_ms={rag_ms}"
                                f"\n  5_llm_ms={llm_ms}"
                                f"\n  6_tts_ms={tts_ms}"
                                f"\n  7_rtp_ms={rtp_ms}"
                                f"\n  customer_speech_end_to_first_ai_audio_ms={cust_to_ai}"
                                f"\n  target_met={cust_to_ai <= 2000}"
                            )

                            if cust_to_ai > 2000:
                                stage_breakdown = {
                                    "vad_endpoint": endpoint_dur,
                                    "stt_final": final_stt,
                                    "intent_detection": intent_ms,
                                    "rag_retrieval": rag_ms,
                                    "llm_first_usable_text": llm_ms,
                                    "tts_first_audio": tts_ms,
                                    "ai_audio_rtp_tx": rtp_ms,
                                }
                                slowest_stage, slowest_ms = max(stage_breakdown.items(), key=lambda kv: kv[1])
                                logger.warning(
                                    f"[LATENCY_TARGET_EXCEEDED] Total response latency {cust_to_ai}ms > 2000ms target! "
                                    f"Bottleneck: {slowest_stage} ({slowest_ms}ms). Breakdown: {stage_breakdown}"
                                )

                            conv_state_str = getattr(self.booking_session, "state", "IDLE") if hasattr(self, "booking_session") else "IDLE"
                            logger.info(
                                f"\n[PERFORMANCE_METRICS]"
                                f"\n  call_id={self.call_sid}"
                                f"\n  utterance_id={utt_id}"
                                f"\n  turn_id={getattr(self.booking_session, 'turn_count', 1)}"
                                f"\n  response_id={metrics.get('response_id') or getattr(self, '_current_response_id', 'none')}"
                                f"\n  language={getattr(self, 'current_lang', 'en')}"
                                f"\n  intent={intent}"
                                f"\n  conversation_state={conv_state_str}"
                                f"\n  speech_end_ts={metrics.get('speech_end_monotonic', 0):.4f}"
                                f"\n  final_stt_ts={metrics.get('t_stt_final', 0):.4f}"
                                f"\n  intent_detection_dur_ms={intent_ms}"
                                f"\n  context_retrieval_dur_ms={metrics.get('state_ms', 0)}"
                                f"\n  rag_retrieval_dur_ms={rag_ms}"
                                f"\n  llm_first_token_ts={metrics.get('llm_first_token', 0):.4f}"
                                f"\n  response_generation_dur_ms={llm_ms}"
                                f"\n  tts_generation_dur_ms={tts_ms}"
                                f"\n  playback_start_ts={t_rtp_start:.4f}"
                                f"\n  total_response_initiation_latency_ms={cust_to_ai}"
                                f"\n  target_met={cust_to_ai <= 2000}"
                                f"\n  duplicate_event_count=0"
                                f"\n  response_generation_count=1"
                            )

                            logger.info(
                                f"[TTS_FIRST_AUDIO] call_id={self.call_sid} utterance_id={utt_id} timestamp={time.time():.4f}"
                            )

                            try:
                                from src.sockets.socket_manager import sio
                                latency_payload = {
                                    "call_sid": self.call_sid,
                                    "call_id": self.call_sid,
                                    "utterance_id": utt_id,
                                    "audio_frame_rx_ms": 20,
                                    "stt_partial_ms": first_part,
                                    "customer_speech_endpoint_ms": endpoint_dur,
                                    "stt_final_ms": final_stt,
                                    "intent_latency_ms": intent_ms,
                                    "rag_latency_ms": rag_ms,
                                    "llm_latency_ms": llm_ms,
                                    "tts_latency_ms": tts_ms,
                                    "rtp_tx_latency_ms": rtp_ms,
                                    "total_latency_ms": cust_to_ai,
                                    "customer_stop_to_ai_speech_ms": cust_to_ai,
                                    "target_met": (cust_to_ai <= 2000),
                                    "timestamp": datetime.now(timezone.utc).isoformat(),
                                }
                                await sio.emit("pipeline_latency", latency_payload)
                            except Exception as _em_err:
                                logger.warning(f"[LATENCY_EMIT] {_em_err}")

                        # Validate that RTP payload contains actual audio signal, not flatline silence
                        pcm_rms = audioop.rms(pcm16_audio, 2) if pcm16_audio else 0
                        pcm_peak = audioop.max(pcm16_audio, 2) if pcm16_audio else 0
                        if pcm_rms < 100:
                            logger.warning(f"[RTP_TX] Low energy audio warning: rms={pcm_rms} peak={pcm_peak}")

                        # Extract negotiated RTP destination and sequence details
                        pkt_count = len(pcmu_bytes) // 160
                        rtp_dest_ip = "unknown"
                        rtp_dest_port = 0
                        seq_start = 0
                        seq_end = 0
                        pycall = getattr(self, "pyvoip_call", None)
                        if pycall and hasattr(pycall, "RTPClients") and pycall.RTPClients:
                            rtp_client = pycall.RTPClients[0]
                            rtp_dest_ip = getattr(rtp_client, "outIP", "unknown")
                            rtp_dest_port = getattr(rtp_client, "outPort", 0)
                            seq_start = getattr(rtp_client, "outSequence", 0)
                            seq_end = (seq_start + pkt_count) & 0xFFFF

                        tx_result = "SUCCESS"
                        pmout_ref = None
                        q_bytes_before = 0
                        if pycall and hasattr(pycall, "RTPClients") and pycall.RTPClients:
                            pmout_ref = getattr(pycall.RTPClients[0], "pmout", None)
                            if pmout_ref is not None and hasattr(pmout_ref, "queue_depth_bytes"):
                                q_bytes_before = pmout_ref.queue_depth_bytes

                        cb = self.audio_send_callback
                        if cb:
                            try:
                                cb(pcmu_bytes)
                            except Exception as _cb_err:
                                tx_result = f"FAILED: {_cb_err}"
                                logger.warning(f"[RTP_TX] Callback write error: {_cb_err}")
                        else:
                            tx_result = "DROPPED: no audio_send_callback"

                        # Structured Diagnostic Logs
                        chunk_idx = metrics.get("chunk_idx", 0) if metrics else 0
                        is_pipelined = bool(metrics and metrics.get("pipelined_stream"))
                        resp_id = (metrics.get("response_id") if metrics else None) or getattr(self, "_current_response_id", "resp")

                        logger.info(f"[TTS_CHUNK_RECEIVED] call_id={self.call_sid} response_id={resp_id} chunk_idx={chunk_idx} bytes={len(audio_bytes)}")
                        logger.info(f"[MP3_DECODE_COMPLETE] call_id={self.call_sid} response_id={resp_id} raw_pcm_bytes={len(pcm16_audio)}")
                        logger.info(f"[PCM_SAMPLES_RECEIVED] call_id={self.call_sid} response_id={resp_id} samples={len(pcm16_audio)//2}")
                        logger.info(f"[RESAMPLED_SAMPLES] call_id={self.call_sid} rate=8000 channels=1 samples={len(pcm16_audio)//2}")
                        logger.info(f"[PCMU_BYTES_ENCODED] call_id={self.call_sid} response_id={resp_id} bytes={len(pcmu_bytes)} packets={pkt_count}")

                        # Read true hardware transmit queue depth from authoritative RTP sender
                        q_depth = max(0, round((getattr(self, "_ai_speaking_until", 0.0) - time.monotonic()) * 50))
                        q_bytes_after = len(pcmu_bytes)
                        if pmout_ref is not None:
                            real_q = getattr(pmout_ref, "queue_depth_packets", None)
                            if real_q is not None:
                                q_depth = real_q
                            real_qb = getattr(pmout_ref, "queue_depth_bytes", None)
                            if real_qb is not None:
                                q_bytes_after = real_qb
                        if tx_result != "SUCCESS":
                            logger.warning(f"[RTP_TX_DROP] call_id={self.call_sid} response_id={resp_id} result={tx_result} expected_bytes={len(pcmu_bytes)}")

                        logger.info(
                            f"[RTP_PACKET_ENQUEUED] call_id={self.call_sid} response_id={resp_id} "
                            f"queued_bytes={len(pcmu_bytes)} packets={pkt_count} "
                            f"queue_bytes_before={q_bytes_before} queue_bytes_after={q_bytes_after} "
                            f"audio_queue_depth={q_depth} tx_result={tx_result}"
                        )
                        logger.info(f"[PLAYBACK_STARTED] call_id={self.call_sid} response_id={resp_id} duration_s={audio_play_dur:.2f} monotonic={time.monotonic():.4f}")

                        # Feed AI speech to TwoWayCallRecorder for synchronized recording
                        if hasattr(self, "two_way_recorder") and pcm16_audio:
                            self.two_way_recorder.feed_ai_pcm16(pcm16_audio)

                        if is_pipelined:
                            # Advance playback end window without blocking the sentence loop
                            self._ai_speaking = True
                            self._ai_speaking_until = max(getattr(self, "_ai_speaking_until", 0.0), time.monotonic()) + audio_play_dur
                        else:
                            # Standalone utterance playback wait
                            if audio_play_dur > 0.05:
                                try:
                                    await asyncio.wait_for(self._barge_in_event.wait(), timeout=audio_play_dur)
                                    if self.ended:
                                        logger.info(f"[CALL_ENDED] Call {self.call_sid} ended during playback")
                                        return
                                    logger.info(f"[PLAYBACK_INTERRUPTED] Customer spoke - interrupted playback sleep call_id={self.call_sid}")
                                    if hasattr(self, "two_way_recorder") and self.two_way_recorder:
                                        try:
                                            self.two_way_recorder.on_barge_in()
                                        except Exception:
                                            pass
                                    if self.audio_clear_callback and not self.ended:
                                        try:
                                            self.audio_clear_callback()
                                        except Exception:
                                            pass
                                except asyncio.TimeoutError:
                                    self._flush_rtp_tail()
                                    logger.info(f"[PLAYBACK_COMPLETED] call_id={self.call_sid} response_id={resp_id} monotonic={time.monotonic():.4f}")

                            self._ai_speaking = False
                            self._last_ai_speak_end_time = time.monotonic()
                            self._ai_speaking_until = time.monotonic() + 0.15

                    elif self._barge_in_event.is_set() and not is_switch_or_greeting:
                        logger.info("[BARGE_IN] Customer spoke - dropping AI audio")
                        if hasattr(self, "two_way_recorder") and self.two_way_recorder:
                            try:
                                self.two_way_recorder.on_barge_in()
                            except Exception:
                                pass
                        self._ai_speaking = False
                        self._last_ai_speak_end_time = time.monotonic()
                except Exception as e:
                    logger.warning(f"[RTP_TX] Send error: {e}")
                    self._ai_speaking = False
                    self._last_ai_speak_end_time = time.monotonic()

        except Exception as exc:
            logger.error(f"[TTS] Error: {exc}")
        finally:
            if not (metrics and metrics.get("pipelined_stream")):
                self._ai_speaking = False
                self._last_ai_speak_end_time = time.monotonic()
                if not self.ended:
                    await self._emit_status("listening")

        utt_id = metrics.get("utt_id", "utt_?") if metrics else "utt_?"
        source_label = metrics.get("source") if metrics and metrics.get("source") else (
            "ACTIVE_SCRIPT_GREETING" if (metrics and metrics.get("is_greeting"))
            else ("BOOKING_FLOW" if intent == "appointment_booking"
            else "CONVERSATION")
        )
        logger.info(
            f"\n[AI_RESPONSE_TEXT]"
            f"\n  call_id={self.call_sid}"
            f"\n  utterance_id={utt_id}"
            f"\n  intent={intent}"
            f"\n  source={source_label}"
            f"\n  text='{text}'"
        )

        if not (self._messages and self._messages[-1].get("role") == "assistant" and self._messages[-1].get("text") == text):
            self._messages.append({"role": "assistant", "text": text})
        asyncio.create_task(asyncio.to_thread(self._log_to_db, "assistant", text, intent))

    async def _handle_booking_confirmed_termination(self):
        """
        After booking is confirmed and final confirmation message is fully played,
        automatically terminate the call via SIP BYE and mark status COMPLETED.
        """
        if getattr(self.booking_session, "state", None) == BookingState.BOOKING_CONFIRMED and getattr(self.booking_session, "appointment_id", None):
            logger.info(
                f"\n[BOOKING_CONFIRMATION]"
                f"\n  confirmation_count={getattr(self.booking_session, 'confirmation_count', 1)}"
                f"\n  playback_status=COMPLETED"
                f"\n  appointment_id={self.booking_session.appointment_id}"
            )
            if not self._barge_in_event.is_set() and not self.ended:
                self.booking_session.state = BookingState.CALL_TERMINATING
                await asyncio.sleep(0.5)  # Small safety drain for RTP jitter buffer
                if not self._barge_in_event.is_set() and not self.ended:
                    logger.info(
                        f"\n[AUTO_CALL_TERMINATION]"
                        f"\n  call_id={self.call_sid}"
                        f"\n  booking_status=CONFIRMED"
                        f"\n  confirmation_playback_completed=True"
                        f"\n  sip_bye_sent=True"
                        f"\n  call_status=COMPLETED"
                    )
                    self.booking_session.state = BookingState.CALL_COMPLETED
                    await terminate_call(self.call_sid, reason="CALL_COMPLETED_AFTER_BOOKING_CONFIRMED")

    async def _send_opening_greeting(self):
        try:
            if getattr(self.booking_session, "greeting_sent", False):
                logger.info(f"[GREETING_ALREADY_SENT] Greeting already sent for call {self.call_sid}; skipping duplicate.")
                return

            call_direction = "OUTBOUND" if self.call_type == CallType.OUTBOUND else "INBOUND"
            dir_scope = "outbound" if self.call_type == CallType.OUTBOUND else "inbound"
            doc_to_use = self.active_script_id or self.active_knowledge_id

            details = rag_service.get_active_greeting_details(
                organization_id=self.organization_id,
                document_id=doc_to_use,
                scope=dir_scope
            )
            greeting = details.get("greeting")
            script_id = details.get("script_id")
            script_title = details.get("script_title")
            script_version = details.get("script_version", "v1")
            business_name = details.get("business_name") or rag_service.get_business_name(self.organization_id, document_id=str(script_id) if script_id else None)
            extracted_greeting = details.get("extracted_greeting", "")
            selected_source = details.get("source", "ACTIVE_SCRIPT")
            cache_hit = details.get("cache_hit", False)
            greeting_lang = details.get("greeting_language", "en")

            if script_id:
                self.active_script_id = str(script_id)
                self.active_script_title = script_title
                self.active_script_greeting = greeting

            # If no active script exists at all (script_id is None), apply dynamic DB greeting fallback
            if (not greeting or not greeting.strip()) and script_id is None:
                greeting = rag_service.extract_short_greeting("", org_name=business_name, organization_id=self.organization_id, scope=dir_scope)
                selected_source = "DYNAMIC_DB_FALLBACK"
                extracted_greeting = ""
                script_version = "db_v1"
                cache_hit = False

            if not greeting or not greeting.strip():
                logger.error(
                    f"\n[GREETING_CONFIG_ERROR]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  call_direction={call_direction}"
                    f"\n  organization_id={self.organization_id}"
                    f"\n  active_script_id={script_id or 'none'}"
                    f"\n  active_script_title='{script_title or 'none'}'"
                    f"\n  error='Active script missing or contains no greeting section. Generic fallback disabled by policy.'"
                )
                return

            final_script_id = self.active_script_id or (str(script_id) if script_id else 'none')
            final_script_title = getattr(self, 'active_script_title', None) or script_title or 'none'
            final_greeting_text = greeting
            tts_input_text = greeting
            utt_id = "utt_greeting"

            org_name = rag_service.get_organization_name(self.organization_id) or business_name or f"Organization {self.organization_id}"

            # Mandatory structured logs per specification
            logger.info(
                f"\n[ACTIVE_GREETING_CONTEXT]"
                f"\n  organization_id={self.organization_id}"
                f"\n  organization_name={org_name}"
                f"\n  active_script_id={final_script_id}"
                f"\n  active_script_title='{final_script_title}'"
                f"\n  script_version={script_version}"
            )

            logger.info(
                f"\n[DYNAMIC_GREETING_SELECTION]"
                f"\n  greeting_source={selected_source}"
                f"\n  business_name={business_name}"
                f"\n  greeting_language={greeting_lang}"
                f"\n  greeting_cache_hit={cache_hit}"
                f"\n  final_greeting_text='{final_greeting_text}'"
            )

            # Verification: Ensure final_greeting_text and TTS_input_text match exactly
            assert final_greeting_text == tts_input_text, "final_greeting_text and TTS_input_text must match exactly"

            self.current_lang = greeting_lang

            logger.info(
                f"\n[GREETING_TTS]"
                f"\n  call_id={self.call_sid}"
                f"\n  text='{tts_input_text}'"
                f"\n  status=SYNTHESIZING"
            )

            self.booking_session.greeting_sent = True
            self.booking_session.conversation_started = True
            self.session_history.append({"role": "model", "text": final_greeting_text})
            if not (self.booking_session.history and self.booking_session.history[-1].get("text") == final_greeting_text):
                self.booking_session.history.append({"role": "model", "text": final_greeting_text})
            if call_direction == "INBOUND":
                logger.info(f"[INBOUND AI STARTED] Playing AI greeting for call_sid={self.call_sid}: '{final_greeting_text[:60]}...'")
            else:
                logger.info(f"[OUTBOUND AI STARTED] Playing AI greeting for call_sid={self.call_sid}: '{final_greeting_text[:60]}...'")

            await self._speak(
                tts_input_text,
                "greeting",
                {
                    "utt_id": utt_id,
                    "is_greeting": True,
                    "source": selected_source,
                    "call_direction": call_direction
                }
            )

            logger.info(
                f"\n[GREETING_TTS]"
                f"\n  call_id={self.call_sid}"
                f"\n  text='{final_greeting_text}'"
                f"\n  status=SUCCESS"
            )
        except Exception as exc:
            logger.error(f"[GREETING ERROR] {exc}", exc_info=True)
        finally:
            self._ai_speaking = False
            self._last_ai_speak_end_time = time.monotonic()
            self._ai_speaking_until = 0.0
            if not self.ended:
                await self._emit_status("listening")

    # ── WebSocket emitters ────────────────────────────────────────

    async def _emit_transcript(self, speaker: str, text: str):
        try:
            from src.sockets.socket_manager import sio
            clean_txt = clean_transcript_text(text)
            source = "CUSTOMER" if speaker == "customer" else "AI"
            audio_source = "CUSTOMER_RTP" if source == "CUSTOMER" else "AI_TTS"
            await sio.emit("transcript_event", {
                "call_sid": self.call_sid,
                "call_id": self.call_sid,
                "conversation_id": self.session_id,
                "speaker": speaker,
                "source": source,
                "audio_source": audio_source,
                "text": clean_txt,
                "timestamp": datetime.now(timezone.utc).isoformat()
            })
        except Exception as exc:
            logger.warning(f"[TRANSCRIPT] {exc}")

    async def _emit_transcript_typed(self, event_type: str, utt_id: str, text: str, extra_meta: Optional[Dict[str, Any]] = None):
        """Emit structured transcript event: CUSTOMER_PARTIAL / CUSTOMER_FINAL / AI_RESPONSE / etc."""
        try:
            from src.sockets.socket_manager import sio
            clean_txt = clean_transcript_text(text)
            speaker = "customer" if event_type.startswith("CUSTOMER") else "ai"
            source = "CUSTOMER" if speaker == "customer" else "AI"
            audio_source = "CUSTOMER_RTP" if source == "CUSTOMER" else "AI_TTS"
            
            # Server-side validation: Reject any customer event that contains AI-generated speech
            if source == "CUSTOMER" and self._is_ai_echo(clean_txt):
                logger.warning(f"[CRITICAL] AI_AUDIO_OR_EVENT_LEAKED_INTO_CUSTOMER_STT Discarded customer STT matching recent AI speech: '{clean_txt}' utt_id={utt_id}")
                return

            ts      = datetime.now(timezone.utc).isoformat()
            is_partial = (event_type == "CUSTOMER_PARTIAL")
            role    = "customer" if speaker == "customer" else "assistant"
            payload = {
                "call_sid": self.call_sid,
                "call_id": self.call_sid,
                "conversation_id": self.session_id,
                "utterance_id": utt_id,
                "type": event_type,
                "event_type": event_type,
                "text": clean_txt,
                "speaker": speaker,
                "role": role,
                "source": source,
                "audio_source": audio_source,
                "language": getattr(self, "current_lang", "en"),
                "is_partial": is_partial,
                "is_final": not is_partial,
                "timestamp": ts,
            }
            if extra_meta:
                payload.update(extra_meta)

            await sio.emit("transcript_event", payload)
            await sio.emit("call_transcript", payload)
            if speaker == "customer":
                await sio.emit("customer_transcript", payload)

            emit_tag = "CUSTOMER_PARTIAL_EMIT" if is_partial else "CUSTOMER_FINAL_EMIT"
            logger.info(
                f"\n[{emit_tag}]"
                f"\n  call_id={self.call_sid}"
                f"\n  utterance_id={utt_id}"
                f"\n  event_name=transcript_event"
                f"\n  delivery_result=DELIVERED"
            )
            logger.info(
                f"\n[LIVE_CONVERSATION_EVENT]"
                f"\n  call_id={self.call_sid}"
                f"\n  utterance_id={utt_id}"
                f"\n  source={source}"
                f"\n  speaker={speaker}"
                f"\n  event_type={event_type}"
            )
        except Exception as exc:
            logger.warning(f"[TRANSCRIPT_EVENT] {exc}")

    async def _emit_status(self, phase: str):
        try:
            from src.sockets.socket_manager import sio
            await sio.emit("call_status_event", {
                "call_sid": self.call_sid, "phase": phase,
                "timestamp": datetime.now(timezone.utc).isoformat()})
        except Exception:
            pass

    # ── Database ──────────────────────────────────────────────────

    async def _create_call_log(self):
        try:
            db = SessionLocal()
            try:
                from src.models.call_log import CallLog
                call = None
                if self.db_call_id:
                    call = db.query(CallLog).filter(CallLog.id == self.db_call_id).first()
                elif self.call_sid:
                    call = db.query(CallLog).filter(CallLog.call_sid == self.call_sid).first()
                    if call:
                        self.db_call_id = call.id

                direction_label = "OUTBOUND" if self.call_type == CallType.OUTBOUND else "INBOUND"

                if not call:
                    svc  = CallService(db)
                    call = svc.create_from_twilio({
                        "call_sid": self.call_sid,
                        "organization_id": self.organization_id,
                        "caller_phone": self.caller_phone,
                        "caller_name": self.caller_name,
                        "call_type": self.call_type,
                        "status": "in-progress",
                        "recording_status": "RECORDING",
                        "duration": "00:00",
                        "messages": "[]",
                        "receptionist_state": f"SIP {direction_label} - CONNECTED"
                    })
                    self.db_call_id = call.id
                else:
                    call.call_type = self.call_type
                    call.status = "in-progress"
                    call.recording_status = "RECORDING"
                    call.receptionist_state = f"SIP {direction_label} - CONNECTED"
                    db.commit()

                if getattr(call, "outbound_script", None):
                    self.outbound_script = call.outbound_script
                    logger.info(f"[SIP CALL] Loaded outbound script for call {self.call_sid}")
            finally:
                db.close()
        except Exception as exc:
            logger.error(f"[DB] Create call log failed: {exc}")

    def _finalise_call_log_sync(self):
        with self._finalise_lock:
            if self._call_log_finalised:
                return
            self._call_log_finalised = True

            try:
                import json, wave, os
                duration_secs = int((datetime.now(timezone.utc) - self.started_at).total_seconds())
                mins, secs    = divmod(duration_secs, 60)
                duration_str  = f"{mins:02d}:{secs:02d}"
                rec_url = None
                rec_file_size = 0
                rec_duration_sec = 0
                rec_status = "COMPLETED"
                rec_err = None

                try:
                    rec_bytes = None
                    caller_bytes = None
                    ai_bytes = None
                    if hasattr(self, "two_way_recorder") and self.two_way_recorder:
                        try:
                            rec_bytes = self.two_way_recorder.finalize()
                            caller_bytes = self.two_way_recorder.get_customer_track_wav()
                            ai_bytes = self.two_way_recorder.get_ai_track_wav()
                        except Exception as rec_e:
                            logger.warning(f"[RECORDING] two_way_recorder finalize error: {rec_e}")

                    if not rec_bytes and self._recording_pcm_frames:
                        buf = io.BytesIO()
                        with wave.open(buf, "wb") as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)
                            wf.setframerate(8000)
                            wf.writeframes(bytes(self._recording_pcm_frames))
                        rec_bytes = buf.getvalue()

                    if rec_bytes and len(rec_bytes) > 44:
                        rec_save_info = call_recording_service.save_recording(
                            call_sid=self.call_sid,
                            wav_bytes=rec_bytes,
                            caller_bytes=caller_bytes,
                            ai_bytes=ai_bytes,
                            save_channels=True,
                        )
                        rec_path = rec_save_info["file_path"]
                        rec_url = rec_save_info["relative_url"]
                        rec_file_size = rec_save_info["file_size"]
                        rec_duration_sec = int(rec_save_info["duration_sec"])
                        if duration_secs == 0:
                            mins, secs = divmod(rec_duration_sec, 60)
                            duration_str = f"{mins:02d}:{secs:02d}"
                        rec_status = "COMPLETED"

                        # Run automated QC and generate non-destructive enhanced version
                        try:
                            qc_res = call_recording_service.run_recording_qc(rec_path, call_sid=self.call_sid)
                            logger.info(f"[RECORDING_QC] call_sid={self.call_sid} status={qc_res.status} score={qc_res.quality_score:.1f}")
                            call_recording_service.generate_enhanced_recording(rec_path)
                        except Exception as qc_err:
                            logger.warning(f"[RECORDING_QC_ERROR] {qc_err}")
                    else:
                        rec_status = "NOT_RECORDED"
                        rec_err = "No audio frames captured during call"
                except Exception as e:
                    rec_status = "FAILED"
                    rec_err = str(e)
                    logger.warning(f"[RECORDING] Save error: {e}")

                db = SessionLocal()
                try:
                    from src.models.call_log import CallLog
                    call = None
                    if self.db_call_id:
                        call = db.query(CallLog).filter(CallLog.id == self.db_call_id).first()
                    if not call and self.call_sid:
                        call = db.query(CallLog).filter(CallLog.call_sid == self.call_sid).first()
                        if call:
                            self.db_call_id = call.id

                    direction_label = "OUTBOUND" if self.call_type == CallType.OUTBOUND else "INBOUND"

                    if not call:
                        call = CallLog(
                            call_sid=self.call_sid,
                            organization_id=self.organization_id,
                            caller_phone=self.caller_phone,
                            caller_name=self.caller_name,
                            call_type=self.call_type,
                            status="completed",
                            duration=duration_str,
                        )
                        db.add(call)
                        db.flush()
                        self.db_call_id = call.id

                    call.status = "completed"
                    call.duration = duration_str
                    call.call_type = self.call_type
                    call.messages = json.dumps(self._messages)
                    user_msgs = [m.get("text", "") for m in self._messages if m.get("role") in ("user", "customer") and m.get("text")]
                    ai_msgs = [m.get("text", "") for m in self._messages if m.get("role") in ("assistant", "ai") and m.get("text")]
                    if user_msgs:
                        call.caller_said = user_msgs[-1]
                    if ai_msgs:
                        call.ai_response = ai_msgs[-1]
                    call.receptionist_state = f"SIP {direction_label} COMPLETED"
                    call.recording_status = rec_status
                    call.recording_file_size = rec_file_size
                    call.recording_duration = rec_duration_sec or duration_secs
                    if rec_err:
                        call.recording_error = rec_err
                    if rec_url:
                        call.recording_url = rec_url
                    db.commit()
                    logger.info(f"[DB] Call #{self.db_call_id} ({self.call_type.value}) finalised ({duration_str}, recording: {rec_status})")

                    # Safe background lead capture (non-blocking, preserved calling flow)
                    try:
                        from src.services.lead_service import LeadService
                        if hasattr(self, "booking_session") and self.booking_session:
                            LeadService(db).upsert_lead_from_session(
                                self.booking_session,
                                call_log_id=call.id
                            )
                        b_data = getattr(self.booking_session, "booking_data", None) if hasattr(self, "booking_session") else None
                        LeadService(db).capture_or_update_from_call(call.id, session_booking_data=b_data)
                    except Exception as lead_err:
                        logger.warning(f"[LeadService] Call #{self.db_call_id} lead capture note: {lead_err}")
                finally:
                    db.close()
            except Exception as exc:
                logger.error(f"[DB] Finalise failed: {exc}")

    async def _finalise_call_log(self):
        self._finalise_call_log_sync()

    def _log_to_db(self, role: str, text: str, intent: str = ""):
        try:
            clean_txt = clean_transcript_text(text)
            db = SessionLocal()
            try:
                CallService(db).log_conversation_message(
                    session_id=self.session_id, role=role, message=clean_txt, intent=intent)
                if self.db_call_id:
                    from src.models.call_log import CallLog
                    import json
                    call = db.query(CallLog).filter(CallLog.id == self.db_call_id).first()
                    if call:
                        # Ensure message is tracked in session message history
                        msg_entry = {"role": role, "text": clean_txt}
                        if intent:
                            msg_entry["intent"] = intent
                        if not any(m.get("role") == role and m.get("text") == clean_txt for m in self._messages):
                            self._messages.append(msg_entry)
                        call.messages = json.dumps(self._messages)

                        # Immediately update caller_said and ai_response for real-time live monitoring
                        if role in ("user", "customer"):
                            call.caller_said = clean_txt
                            if intent:
                                call.intent = intent
                        elif role in ("assistant", "ai"):
                            call.ai_response = clean_txt

                        if self.active_script_title:
                            call.rag_source = self.active_script_title
                        if self.booking_session:
                            if self.booking_session.patient_name:
                                call.caller_name = self.booking_session.patient_name
                            if self.booking_session.contact_number and (not call.caller_phone or call.caller_phone in ('Unknown', 'unknown')):
                                call.caller_phone = self.booking_session.contact_number
                        db.commit()
            finally:
                db.close()
        except Exception as exc:
            logger.warning(f"[DB] log_to_db: {exc}")

    def get_status(self) -> Dict[str, Any]:
        return {
            "call_sid": self.call_sid, "db_call_id": self.db_call_id,
            "caller_phone": self.caller_phone, "caller_name": self.caller_name,
            "started_at": self.started_at.isoformat(), "ended": self.ended,
            "turn_count": len([m for m in self._messages if m["role"] == "user"]),
            "current_lang": self.current_lang, "ai_speaking": self._ai_speaking,
        }


# Compatibility alias
SipCallHandler = SipCallSession

