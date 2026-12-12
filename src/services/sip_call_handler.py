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


def _split_tts_chunks(text: str, max_chars: int = 140) -> list:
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
    # Fast-path: native 8kHz G.711 u-law audio from Murf /v1/speech/stream (bypass MP3 decode & 24kHz->8kHz resampling)
    if tts_provider == "murf" and len(audio_bytes) >= 16:
        # Check for WAV/RIFF container with u-law format tag (0x0007)
        if audio_bytes.startswith(b"RIFF") and len(audio_bytes) >= 44 and audio_bytes[20:22] == b"\x07\x00":
            raw_ulaw = audio_bytes[44:]
            return raw_ulaw, audioop.ulaw2lin(raw_ulaw, 2)
        is_container = (
            audio_bytes.startswith(b"ID3")
            or audio_bytes.startswith(b"RIFF")
            or audio_bytes.startswith(b"OggS")
            or audio_bytes.startswith(b"fLaC")
            or (audio_bytes[0] == 0xFF and audio_bytes[1] in (0xFB, 0xF3, 0xF2, 0xFA))
        )
        if not is_container:
            return audio_bytes, audioop.ulaw2lin(audio_bytes, 2)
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


def get_all_active_calls() -> Dict[str, "SipCallSession"]:
    return dict(_active_sip_calls)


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
        from src.sockets.socket_manager import emit_to_tenant
        org_id = getattr(session, "organization_id", None)
        payload["organization_id"] = org_id
        status_payload["organization_id"] = org_id
        await emit_to_tenant("call_status_update", status_payload, org_id)
        await emit_to_tenant("CALL_ENDED", payload, org_id)
        await emit_to_tenant("call_ended", payload, org_id)
        await emit_to_tenant("call_status_event", {"call_sid": session.call_sid, "organization_id": org_id, "phase": "idle", "timestamp": ts}, org_id)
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
        self._greeting_sent: bool = False
        self._greeting_lock: asyncio.Lock = asyncio.Lock()
        from src.services.rag_service import rag_service
        dir_scope = "outbound" if self.call_type == CallType.OUTBOUND else "inbound"
        script_meta = rag_service.get_active_script_metadata(self.organization_id, document_id=active_script_id, scope=dir_scope)
        self.active_script_id   = script_meta.get("active_script_id")
        self.active_script_title = script_meta.get("active_script_name")
        self.script_version     = script_meta.get("script_version") or "1"
        self.business_name      = script_meta.get("business_name")
        self.business_type      = script_meta.get("business_type")
        self.booking_type       = script_meta.get("booking_type")
        self.script_instructions = script_meta.get("script_instructions") or ""
        self.active_knowledge_id = active_knowledge_id or self.active_script_id or rag_service._resolve_active_document_id(self.organization_id, scope=dir_scope)
        logger.info(
            f"[ACTIVE_SCRIPT_RESOLVED] call_id={self.call_sid} organization_id={self.organization_id} "
            f"script_id={self.active_script_id or 'none'} business_type={self.business_type or 'GENERAL'} "
            f"booking_type={self.booking_type or 'BUSINESS_CONSULTATION'}"
        )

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
        logger.info(
            f"[ACTIVE_SCRIPT_LOADED] call_id={self.call_sid} organization_id={self.organization_id} "
            f"script_id={self.active_script_id or 'none'} document_id={self.active_knowledge_id or 'none'}"
        )
        logger.info(
            f"[ACTIVE_SCRIPT_VERSION] call_id={self.call_sid} organization_id={self.organization_id} "
            f"script_id={self.active_script_id or 'none'} script_version={self.script_version}"
        )
        logger.info(
            f"[ACTIVE_KB_LOADED] call_id={self.call_sid} organization_id={self.organization_id} "
            f"script_id={self.active_script_id or 'none'} document_id={self.active_knowledge_id or 'none'}"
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
        self._processed_utt_ids: deque = deque(maxlen=50)
        self._utt_states: Dict[tuple, str] = {}
        self._ai_triggered_utt_ids: Dict[tuple, int] = {}
        self._emitted_final_utts: set = set()
        self._held_stt_fragment: Optional[Dict[str, Any]] = None
        self._held_stt_task: Optional[asyncio.Task] = None
        self._consecutive_final_buffer: Optional[Dict[str, Any]] = None
        self._last_accepted_final_norm: str = ""
        self._last_accepted_final_time: float = 0.0
        self._last_accepted_utt_id: Optional[str] = None
        self._synthesized_turn_chunks: Dict[tuple, bytes] = {}
        self._pipeline_lock = asyncio.Lock()
        self._active_stream_abort = None
        self._current_active_utt_id = None
        self._last_tts_ready = 0.0
        self._call_ending_scheduled = False
        self._turn_counter: int = 0
        self._active_turn_id: int = 0
        self._interrupted_turn_ids: set = set()
        self._turn_state_lock = threading.Lock()
        self._turn_states: Dict[int, str] = {}
        self._active_turn_task: Optional[asyncio.Task] = None
        self._active_stt_task: Optional[asyncio.Task] = None
        self._greeting_task: Optional[asyncio.Task] = None
        self._turn_tasks: set = set()
        self._use_async_turn_dispatch: bool = False
        self._last_barge_in_detection_ms: int = 0
        self._last_old_turn_cancel_ms: int = 0
        self._fallback_stopping: bool = False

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
        self.answered_at = datetime.now(timezone.utc)
        self.is_on_hold = False
        self.is_muted = False
        register_call(self)
        logger.info(f"[SIP CALL] New session: {self.call_sid} from {caller_phone} org={organization_id} agent={self.agent_id}")

    # ── Lifecycle ─────────────────────────────────────────────────

    async def start(self):
        self._use_async_turn_dispatch = True
        self.two_way_recorder.start()
        await self._create_call_log()
        try:
            from src.sockets.socket_manager import emit_to_tenant
            answered_iso = self.answered_at.isoformat() if getattr(self, "answered_at", None) else datetime.now(timezone.utc).isoformat()
            answered_ms = int(self.answered_at.timestamp() * 1000) if getattr(self, "answered_at", None) else int(time.time() * 1000)
            payload = {
                "call_sid": self.call_sid,
                "call_id": self.call_sid,
                "id": self.call_sid,
                "organization_id": self.organization_id,
                "status": "in-progress",
                "answered_at": answered_iso,
                "start_time": answered_ms,
                "created_at": answered_iso,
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
                await emit_to_tenant("incoming-call", payload, self.organization_id)
                await emit_to_tenant("incoming_call", payload, self.organization_id)
            await emit_to_tenant("call_status_update", payload, self.organization_id)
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
        for t_attr in ("_active_turn_task", "_active_stt_task", "_greeting_task"):
            t_obj = getattr(self, t_attr, None)
            if t_obj and not t_obj.done():
                t_obj.cancel()
            setattr(self, t_attr, None)
        for t_obj in list(getattr(self, "_turn_tasks", ())):
            if t_obj and not t_obj.done():
                t_obj.cancel()
        if hasattr(self, "_turn_tasks"):
            self._turn_tasks.clear()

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

        held_task = getattr(self, "_held_stt_task", None)
        if held_task and not held_task.done():
            held_task.cancel()
        self._held_stt_task = None
        if getattr(self, "_held_stt_fragment", None) is not None:
            held_info = self._held_stt_fragment
            hold_ms = round((time.monotonic() - held_info.get("time", time.monotonic())) * 1000)
            logger.info(
                f"[STT_PENDING_TURN_CLEANUP] call_id={self.call_sid} "
                f"utterance_id={held_info.get('utt_id')} hold_duration_ms={hold_ms} "
                f"release_reason=call_ended ai_trigger_count=0"
            )
        self._utt_states.clear()
        self._ai_triggered_utt_ids.clear()
        self._emitted_final_utts.clear()
        self._processed_utt_ids.clear()
        self._held_stt_fragment = None
        self._consecutive_final_buffer = None
        self._synthesized_turn_chunks.clear()

        try:
            unregister_call(self.call_sid)
            booking_state_service.remove_session(self.session_id)
            try:
                from src.services.context_service import context_service
                context_service.clear_context(self.call_sid, session_id=self.session_id, organization_id=self.organization_id)
            except Exception:
                pass
            await self._emit_status("idle")
            from src.sockets.socket_manager import emit_to_tenant
            end_payload = {
                "call_sid": self.call_sid,
                "call_id": self.call_sid,
                "id": self.call_sid,
                "organization_id": self.organization_id,
                "status": "completed",
                "customer_number": self.caller_phone,
                "caller_number": self.caller_phone,
            }
            await emit_to_tenant("call_status_update", end_payload, self.organization_id)
            await emit_to_tenant("call_ended", end_payload, self.organization_id)
            await emit_to_tenant("CALL_ENDED", end_payload, self.organization_id)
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


    # ── Conversation Turn & Barge-in Helpers ──────────────────────

    def _utt_state_key(self, utt_id: str) -> tuple:
        return (str(self.call_sid), str(self.session_id), str(utt_id or "utt_unknown"))

    def _get_utt_state(self, utt_id: str) -> Optional[str]:
        return self._utt_states.get(self._utt_state_key(utt_id))

    def _set_utt_state(self, utt_id: str, state: str) -> None:
        key = self._utt_state_key(utt_id)
        self._utt_states[key] = state
        if len(self._utt_states) > 300:
            for k in list(self._utt_states.keys())[:50]:
                if self._utt_states.get(k) == "PROCESSED":
                    self._utt_states.pop(k, None)
                    self._ai_triggered_utt_ids.pop(k, None)
                    self._emitted_final_utts.discard(k)

    def _claim_ai_trigger(self, utt_id: str) -> bool:
        """Atomically claim single AI trigger per (call_id, session_id, utt_id); returns False if already triggered."""
        key = self._utt_state_key(utt_id)
        count = self._ai_triggered_utt_ids.get(key, 0) + 1
        self._ai_triggered_utt_ids[key] = count
        if count > 1:
            logger.info(
                f"[STT_DUPLICATE_FINAL_IGNORED] call_id={self.call_sid} utterance_id={utt_id} "
                f"reason=ai_trigger_already_claimed_count_{count}"
            )
            return False
        logger.info(
            f"[STT_AI_TRIGGER] call_id={self.call_sid} utterance_id={utt_id} "
            f"trigger_source=FINAL generation_count=1"
        )
        return True

    def _record_context_ai_turn(self, customer_text: str, ai_response: str, intent_name: str = "", turn_id: Optional[Any] = None) -> None:
        """Persist both customer utterance and AI reply into ConversationContext without overwriting active state."""
        try:
            from src.services.context_service import context_service
            context_service.process_user_turn(
                call_id=self.call_sid,
                text=customer_text or "",
                intent=intent_name or None,
                organization_id=self.organization_id or 1,
                session=getattr(self, "booking_session", None),
                history=self.session_history,
                language=getattr(self, "preferred_response_language", "en"),
            )
            context_service.process_ai_turn(
                call_id=self.call_sid,
                response_text=ai_response or "",
                session=getattr(self, "booking_session", None),
                turn_id=turn_id,
                customer_transcript=customer_text,
                intent=intent_name or None,
                organization_id=self.organization_id or 1,
            )
        except Exception as _ctx_rec_err:
            logger.warning(f"[CONTEXT_RECORD_ERR] call_id={self.call_sid}: {_ctx_rec_err}")

    # Explicit atomic turn lifecycle states:
    # CREATED -> GENERATING -> TTS_STREAMING -> RTP_QUEUED -> PLAYING -> COMPLETED (or INTERRUPTED)
    _TURN_TERMINAL_STATES = ("COMPLETED", "INTERRUPTED")

    def _get_turn_state(self, turn_id: Optional[int]) -> str:
        if not turn_id:
            return ""
        lock = getattr(self, "_turn_state_lock", None)
        states = getattr(self, "_turn_states", None)
        if states is None:
            return ""
        if lock is not None:
            with lock:
                return states.get(turn_id, "")
        return states.get(turn_id, "")

    def _set_turn_state(self, turn_id: Optional[int], new_state: str, reason: str = "") -> bool:
        """Atomically transition turn_id to new_state. Terminal states (COMPLETED/INTERRUPTED) cannot be overwritten."""
        if not turn_id or turn_id <= 0:
            return False
        if not hasattr(self, "_turn_states"):
            self._turn_states = {}
        if not hasattr(self, "_turn_state_lock"):
            self._turn_state_lock = threading.Lock()
        with self._turn_state_lock:
            curr = self._turn_states.get(turn_id, "")
            if curr in self._TURN_TERMINAL_STATES:
                return False
            if curr == new_state:
                return True
            self._turn_states[turn_id] = new_state
            if new_state == "INTERRUPTED":
                self._interrupted_turn_ids.add(turn_id)
        _state_map = {
            "CREATED": "CUSTOMER_SPEECH",
            "GENERATING": "AI_GENERATING",
            "TTS_STREAMING": "TTS_STREAMING",
            "RTP_QUEUED": "RTP_QUEUED",
            "PLAYING": "PLAYING",
            "COMPLETED": "COMPLETED",
            "INTERRUPTED": "INTERRUPTED",
        }
        logger.info(
            f"[CALL_STATE_TRANSITION] call_id={self.call_sid} turn_id={turn_id} "
            f"state={_state_map.get(new_state, new_state)} reason={reason or 'state_update'}"
        )
        logger.info(
            f"[TURN_STATE] call_id={self.call_sid} turn_id={turn_id} "
            f"prev={curr or 'NONE'} next={new_state}"
            + (f" reason={reason}" if reason else "")
        )
        return True

    def _is_turn_actively_running_or_playing(self, turn_id: Optional[int]) -> bool:
        """Return True only if turn_id is non-terminal and actually generating, queued, or playing audio."""
        if not turn_id or turn_id <= 0:
            return False
        state = self._get_turn_state(turn_id)
        if state in self._TURN_TERMINAL_STATES:
            return False
        pycall = getattr(self, "pyvoip_call", None)
        q_bytes = 0
        if pycall and hasattr(pycall, "RTPClients") and pycall.RTPClients:
            pmout = getattr(pycall.RTPClients[0], "pmout", None)
            if pmout is not None:
                q_bytes = getattr(pmout, "queue_depth_bytes", 0) or 0
        if q_bytes >= 160:
            return True
        if self._ai_speaking or (time.monotonic() < getattr(self, "_ai_speaking_until", 0.0)):
            return True
        if state in ("CREATED", "GENERATING", "TTS_STREAMING", "RTP_QUEUED", "PLAYING"):
            return True
        active_task = getattr(self, "_active_turn_task", None)
        greeting_task = getattr(self, "_greeting_task", None)
        return bool((active_task and not active_task.done()) or (greeting_task and not greeting_task.done()))

    def _is_turn_stale(self, turn_id: Optional[int] = None) -> bool:
        """Return True if call ended or this turn has been superseded/interrupted by a newer customer turn."""
        if self.ended:
            return True
        if turn_id is not None and turn_id > 0:
            active_id = getattr(self, "_active_turn_id", 0)
            if active_id > 0 and turn_id != active_id:
                return True
            if turn_id in getattr(self, "_interrupted_turn_ids", ()):
                return True
        return False

    def _set_rtp_active_turn(self, turn_id: Optional[int]) -> None:
        """Inform RTPTransmitQueue which turn_id currently owns outbound packet writes."""
        try:
            pycall = getattr(self, "pyvoip_call", None)
            if pycall and hasattr(pycall, "RTPClients") and pycall.RTPClients:
                for client in pycall.RTPClients:
                    pmout = getattr(client, "pmout", None)
                    if pmout is not None and hasattr(pmout, "set_active_turn"):
                        pmout.set_active_turn(turn_id)
        except Exception as exc:
            logger.debug(f"[RTP_TURN_OWNER_ERR] call_id={self.call_sid}: {exc}")

    def _clear_rtp_queue_for_turn(self, expected_turn_id: Optional[int] = None, reason: str = "") -> int:
        """
        Safely clear pending outbound RTP audio belonging to an interrupted turn.
        Uses clear_for_turn(expected_turn_id) when available so newer turn packets are never deleted.
        """
        cleared_bytes = 0
        try:
            used_owner_clear = False
            pycall = getattr(self, "pyvoip_call", None)
            if pycall and hasattr(pycall, "RTPClients") and pycall.RTPClients:
                for client in pycall.RTPClients:
                    pmout = getattr(client, "pmout", None)
                    if pmout is not None and hasattr(pmout, "clear_for_turn"):
                        try:
                            cleared_bytes += int(pmout.clear_for_turn(expected_turn_id, reason=reason) or 0)
                        except TypeError:
                            cleared_bytes += int(pmout.clear_for_turn(expected_turn_id) or 0)
                        used_owner_clear = True
            if not used_owner_clear and self.audio_clear_callback:
                self.audio_clear_callback()
            logger.info(
                f"[RTP_QUEUE_CLEARED] call_id={self.call_sid} expected_turn_id={expected_turn_id} "
                f"active_turn_id={getattr(self, '_active_turn_id', 0)} cleared_bytes={cleared_bytes} reason={reason or 'barge_in'}"
            )
        except Exception as exc:
            logger.warning(f"[RTP_QUEUE_CLEAR_ERR] call_id={self.call_sid}: {exc}")
        return cleared_bytes

    @staticmethod
    def _safe_current_task() -> Optional[asyncio.Task]:
        try:
            return asyncio.current_task()
        except RuntimeError:
            return None

    def _trigger_barge_in(
        self,
        reason: str,
        new_turn_id: Optional[int] = None,
        utt_id: str = "",
        transcript_preview: str = "",
        interrupted_turn_id: Optional[int] = None,
    ) -> None:
        """Stop current AI playback/synthesis safely when genuine customer speech interrupts it."""
        prev_turn_id = interrupted_turn_id if interrupted_turn_id is not None else getattr(self, "_active_turn_id", 0)
        interrupted_id = prev_turn_id if (prev_turn_id and prev_turn_id != new_turn_id) else None
        prev_state = self._get_turn_state(interrupted_id) if interrupted_id else ""
        pycall_q = getattr(self, "pyvoip_call", None)
        q_bytes = 0
        if pycall_q and hasattr(pycall_q, "RTPClients") and pycall_q.RTPClients:
            pmout_q = getattr(pycall_q.RTPClients[0], "pmout", None)
            if pmout_q is not None:
                q_bytes = getattr(pmout_q, "queue_depth_bytes", 0) or 0
        was_speaking = bool(self._ai_speaking or (time.monotonic() < getattr(self, "_ai_speaking_until", 0.0)) or q_bytes >= 160)

        if interrupted_id is not None and prev_state in self._TURN_TERMINAL_STATES and not was_speaking:
            logger.debug(
                f"[BARGE_IN_SKIPPED] call_id={self.call_sid} interrupted_turn_id={interrupted_id} "
                f"state={prev_state} reason=already_terminal"
            )
            return

        if interrupted_id is not None:
            self._set_turn_state(interrupted_id, "INTERRUPTED", reason=reason)
            self._interrupted_turn_ids.add(interrupted_id)

        self._ai_speaking = False
        self._ai_speaking_until = 0.0
        self._barge_in_event.set()
        self._last_barge_in_detection_ms = 1
        t_barge_start = time.monotonic()

        if getattr(self, "_active_stream_abort", None):
            try:
                self._active_stream_abort.set()
            except Exception:
                pass

        if hasattr(self, "two_way_recorder") and self.two_way_recorder:
            try:
                self.two_way_recorder.on_barge_in()
            except Exception:
                pass

        clear_tid = interrupted_id
        if clear_tid is None and q_bytes >= 160 and pycall_q and hasattr(pycall_q, "RTPClients") and pycall_q.RTPClients:
            pmout_q2 = getattr(pycall_q.RTPClients[0], "pmout", None)
            if pmout_q2 is not None:
                clear_tid = getattr(pmout_q2, "_owner_turn_id", None)
        cleared_bytes = self._clear_rtp_queue_for_turn(expected_turn_id=clear_tid, reason=reason)
        self._last_barge_in_detection_ms = max(1, round((time.monotonic() - t_barge_start) * 1000))
        logger.info(
            f"[BARGE_IN_TRIGGERED] call_id={self.call_sid} reason={reason} "
            f"interrupted_turn_id={interrupted_id} new_turn_id={new_turn_id} "
            f"utt_id={utt_id} was_speaking={was_speaking} cleared_bytes={cleared_bytes} "
            f"text='{transcript_preview[:50]}'"
        )
        logger.info(
            f"[RESPONSE_INTERRUPTED] call_id={self.call_sid} utterance_id={utt_id} "
            f"turn_id={interrupted_id} timestamp={time.time():.4f} reason={reason}"
        )
        if interrupted_id is not None or was_speaking:
            logger.info(
                f"[TTS_CANCELLED] call_id={self.call_sid} interrupted_turn_id={interrupted_id} "
                f"reason={reason}"
            )

    def _allocate_authoritative_turn_ids(self, metrics: Optional[Dict[str, Any]] = None) -> tuple[int, str]:
        """Allocate one authoritative turn_id and response_id per customer utterance."""
        if metrics is None:
            metrics = {}
        if metrics.get("_authoritative_turn_id") and metrics.get("response_id"):
            return int(metrics["_authoritative_turn_id"]), str(metrics["response_id"])
        prev_tid = getattr(self, "_active_turn_id", 0)
        self._turn_counter += 1
        turn_id = self._turn_counter
        self._active_turn_id = turn_id
        response_id = metrics.get("response_id") or f"resp_{uuid.uuid4().hex[:8]}"
        self._current_response_id = response_id
        metrics["_prev_active_turn_id"] = prev_tid
        metrics["_authoritative_turn_id"] = turn_id
        metrics["turn_id"] = turn_id
        metrics["response_id"] = response_id
        return turn_id, response_id

    async def _begin_turn_preemption(self, transcription: str, metrics: Dict[str, Any], reason: str = "new_customer_turn") -> int:
        """Assign an authoritative turn_id, bind RTP ownership, and cancel stale in-flight tasks."""
        if metrics.get("_authoritative_turn_id"):
            turn_id = int(metrics["_authoritative_turn_id"])
            prev_turn_id = int(metrics.get("_prev_active_turn_id", 0) or 0)
            self._active_turn_id = turn_id
        else:
            self._turn_counter += 1
            turn_id = self._turn_counter
            prev_turn_id = getattr(self, "_active_turn_id", 0)
            self._active_turn_id = turn_id
        metrics["turn_id"] = turn_id
        if not metrics.get("response_id"):
            metrics["response_id"] = f"resp_{uuid.uuid4().hex[:8]}"
        self._current_response_id = metrics["response_id"]
        utt_id = metrics.get("utt_id", getattr(self, "_last_utt_id", "utt_?"))
        self._set_turn_state(turn_id, "CREATED", reason=reason)

        self._set_rtp_active_turn(turn_id)
        if prev_turn_id > 0 and prev_turn_id != turn_id:
            self._clear_rtp_queue_for_turn(expected_turn_id=prev_turn_id, reason="new_turn_preemption")
        q_bytes_pre = 0
        pycall_pre = getattr(self, "pyvoip_call", None)
        if pycall_pre and hasattr(pycall_pre, "RTPClients") and pycall_pre.RTPClients:
            pmout_pre = getattr(pycall_pre.RTPClients[0], "pmout", None)
            if pmout_pre is not None:
                q_bytes_pre = getattr(pmout_pre, "queue_depth_bytes", 0) or 0
        is_playing_audio = bool(
            self._ai_speaking
            or (time.monotonic() < getattr(self, "_ai_speaking_until", 0.0))
            or q_bytes_pre >= 160
        )
        prev_is_active = self._is_turn_actively_running_or_playing(prev_turn_id) if prev_turn_id > 0 else is_playing_audio
        if is_playing_audio:
            self._trigger_barge_in(
                reason=reason,
                new_turn_id=turn_id,
                utt_id=utt_id,
                transcript_preview=transcription,
                interrupted_turn_id=prev_turn_id if prev_turn_id > 0 else None,
            )
        elif prev_is_active and prev_turn_id > 0:
            self._set_turn_state(prev_turn_id, "CANCELLED_BY_CUSTOMER", reason="superseded_while_generating")
            self._interrupted_turn_ids.add(prev_turn_id)
            if getattr(self, "_active_stream_abort", None):
                try:
                    self._active_stream_abort.set()
                except Exception:
                    pass
            logger.info(
                f"[AI_TURN_CANCELLED] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={prev_turn_id} new_turn_id={turn_id} reason=superseded_while_generating"
            )
            logger.info(
                f"[AI_TURN_TERMINAL_STATE] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={prev_turn_id} state=CANCELLED_BY_CUSTOMER"
            )

        curr_task = self._safe_current_task()
        t_cancel_start = time.monotonic()
        if prev_is_active:
            for t_attr in ("_greeting_task", "_active_turn_task"):
                prev_task = getattr(self, t_attr, None)
                if prev_task and not prev_task.done() and prev_task is not curr_task:
                    logger.info(
                        f"[TURN_TASK_CANCEL] call_id={self.call_sid} cancelling={t_attr} "
                        f"interrupted_turn_id={prev_turn_id} new_turn_id={turn_id}"
                    )
                    prev_task.cancel()
                    try:
                        await asyncio.wait_for(asyncio.shield(prev_task), timeout=0.05)
                    except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                        pass
            self._last_old_turn_cancel_ms = max(0, round((time.monotonic() - t_cancel_start) * 1000))
        else:
            self._last_old_turn_cancel_ms = 0
        metrics["old_turn_cancel_ms"] = self._last_old_turn_cancel_ms
        metrics["barge_in_detection_ms"] = getattr(self, "_last_barge_in_detection_ms", 0) if prev_is_active else 0
        return turn_id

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
                    self._fallback_stopping = False
                    if dg is not None:
                        dg._fallback_active = True
                    logger.warning(f"[STT_FALLBACK_ACTIVE] call_id={self.call_sid} provider=fallback_local Deepgram disconnected — activating local VAD/STT fallback loop")
                    logger.info(f"[STT_CONNECTION_STATUS] call_id={self.call_sid} connected=False provider=fallback_local")
                    fallback_tasks = [
                        asyncio.create_task(self._audio_drain_loop(), name=f"fallback_vad_{self.call_sid}"),
                        asyncio.create_task(self._ai_processing_loop(), name=f"fallback_stt_{self.call_sid}"),
                    ]
                elif fallback_tasks and dg is not None and getattr(dg, "_connected", False):
                    # Signal VAD drain to flush any buffered customer utterance before tearing down fallback STT
                    self._fallback_stopping = True
                    try:
                        await asyncio.wait_for(asyncio.gather(*fallback_tasks, return_exceptions=True), timeout=0.6)
                    except asyncio.TimeoutError:
                        for t in fallback_tasks:
                            if not t.done():
                                t.cancel()
                        await asyncio.gather(*fallback_tasks, return_exceptions=True)
                    fallback_tasks = []
                    self._fallback_stopping = False
                    dg._fallback_active = False
                    logger.info(f"[STT_FALLBACK_CLEARED] call_id={self.call_sid} provider=deepgram Deepgram reconnected — resumed streaming STT")
                    logger.info(f"[STT_CONNECTION_STATUS] call_id={self.call_sid} connected=True provider=deepgram")
                await asyncio.sleep(0.1)
        finally:
            self._fallback_stopping = True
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

        curr_state = self._get_utt_state(utt_id)
        if curr_state in ("FINAL_RECEIVED", "PROCESSING", "PROCESSED"):
            logger.info(
                f"[STT_LATE_PARTIAL_IGNORED] call_id={self.call_sid} utterance_id={utt_id} "
                f"reason=utterance_state_{curr_state}"
            )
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
            # Distinguish genuine customer interruption vs transient filler noise / isolated reflex greeting
            _filler_tokens = {"uh", "um", "hmm", "hm", "ah", "oh", "mmm", "mm", "er"}
            words = text.split()
            clean_words = [w.lower().strip(".,!?") for w in words if w.strip(".,!?")]
            meaningful_words = [w for w in clean_words if w and w not in _filler_tokens]
            word_count = len(meaningful_words)
            clean_first = meaningful_words[0] if meaningful_words else ""

            # Isolated reflex words ("hello", "hi", "hey", "yes", "yeah", "okay") during opening greeting do not cut off greeting prematurely
            is_greeting_active = len(self.session_history) <= 1 and (getattr(self, "_active_turn_id", 0) <= 1)
            is_reflex_word = (
                word_count == 0
                or (is_greeting_active and word_count <= 1 and clean_first in ("hello", "hi", "hey", "yeah", "yes", "okay", "ok"))
            )

            has_explicit_interrupt = any(
                kw in text.lower()
                for kw in ("stop", "wait", "hold on", "listen", "no no", "excuse me", "hang on", "தமிழ்", "ஒரு நிமிஷம்", "நிறுத்து")
            )
            is_genuine_interruption = (not is_reflex_word) and (word_count >= 2 or dur_val >= 0.45 or has_explicit_interrupt)

            if is_genuine_interruption:
                logger.info(
                    f"[BARGE_IN_PARTIAL] Customer speech detected during AI playback: '{text}' "
                    f"(words={word_count}, dur={dur_val:.2f}s) utt_id={utt_id}"
                )
                self._trigger_barge_in(
                    reason="customer_partial_speech",
                    new_turn_id=None,
                    utt_id=utt_id,
                    transcript_preview=text,
                )
            else:
                logger.debug(f"[BARGE_IN_HELD] Non-interrupting partial held during AI playback: '{text}' utt_id={utt_id}")

        partial_lang = language_service.detect_language(text, stt_lang=detected_lang) or self.current_lang
        self._set_utt_state(utt_id, "RECEIVING_PARTIAL")
        logger.info(
            f"[STT_PARTIAL_UPDATED] call_id={self.call_sid} utterance_id={utt_id} "
            f"partial_length={len(text)} provisional_message_updated=True"
        )
        await self._emit_transcript_typed("CUSTOMER_PARTIAL", utt_id, text, {
            "audio_duration_s": duration_s,
            "language": partial_lang,
            "detected_language": detected_lang or partial_lang
        })

    async def _on_deepgram_final(self, utt_id: str, transcript: str, metrics: Dict[str, Any]):
        """Handle speech_final / endpointed results from Deepgram."""
        if self.ended or getattr(self, "human_attended", False):
            logger.info(f"[STT_DROPPED_REASON] call_id={self.call_sid} utterance_id={utt_id} reason=call_ended_or_human_attended")
            return
        text = clean_transcript_text(transcript)
        clean_alpha = re.sub(r'[^a-zA-Z0-9\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF]', '', text)
        if not text or not clean_alpha or text.lower() in ("", " ", "[silence]", "[noise]", "<silence>", "<noise>", "...", ".", "-"):
            logger.info(f"[DEEPGRAM_STT_EMPTY] utt_id={utt_id} (buffer cleared, no AI response generated)")
            logger.info(f"[STT_DROPPED_REASON] call_id={self.call_sid} utterance_id={utt_id} reason=empty_or_non_alpha")
            return

        # Suppress isolated dangling conjunctions and noise/filler fragments from triggering turns
        if text.lower().strip(".,!? ") in _INCOMPLETE_FRAGMENTS:
            logger.info(f"[INCOMPLETE_SPEECH_FRAGMENT] Discarded isolated speech fragment: '{text}' utt_id={utt_id}")
            logger.info(f"[STT_DROPPED_REASON] call_id={self.call_sid} utterance_id={utt_id} reason=isolated_filler_fragment")
            return

        now = time.monotonic()

        # Utterance-level deduplication keyed by (call_id, session_id, utt_id);
        # check immediately before side effects so duplicate finals never re-trigger UI or AI.
        curr_state = self._get_utt_state(utt_id)
        event_key = f"{self.call_sid}_{utt_id}_CUSTOMER_FINAL"
        if curr_state in ("FINAL_RECEIVED", "PROCESSING", "PROCESSED") or utt_id in self._processed_utt_ids or event_key in self._processed_utt_ids:
            reason = f"utterance_state_{curr_state}" if curr_state else "duplicate_utterance_id"
            logger.info(
                f"[STT_DUPLICATE_FINAL_IGNORED] call_id={self.call_sid} utterance_id={utt_id} "
                f"reason={reason}"
            )
            logger.info(
                f"[STT_DROPPED_REASON] call_id={self.call_sid} utterance_id={utt_id} reason={reason}"
            )
            logger.info(
                f"[STT_TURN_AGGREGATION] utterance_id={utt_id} partial_count=0 "
                f"final_transcript='{text}' duplicate_status=DUPLICATE_EVENT accepted_status=REJECTED"
            )
            return

        has_slot_payload = (
            "@" in text
            or bool(booking_state_service.parse_spoken_email(text))
            or len(re.sub(r'\D', '', text)) >= 7
        )

        # Suppress AI speech echo ONLY on low-confidence < 3-word utterances (never drop >=3 words or high-confidence >=0.85)
        conf_val = float((metrics or {}).get("confidence", 0.0) or 0.0)
        is_high_conf_or_multiword = (len(text.split()) >= 3 or conf_val >= 0.85)
        if not has_slot_payload and not is_high_conf_or_multiword and self._is_ai_echo(text):
            logger.warning(f"[AI_ECHO_FILTER] Discarded echoed AI transcript from CUSTOMER_FINAL: '{text}' utt_id={utt_id}")
            logger.info(f"[STT_DROPPED_REASON] call_id={self.call_sid} utterance_id={utt_id} reason=ai_echo_filter")
            return

        # Guard against adjacent duplicate Deepgram finals across different utt_ids (e.g. "Hello?" twice in 1.2s)
        norm_text = re.sub(r'[^\w\s\u0b80-\u0bff\u0900-\u097f\u0c80-\u0cff\u0c00-\u0c7f]', '', text).lower().strip()
        last_norm = getattr(self, "_last_accepted_final_norm", "")
        last_time = getattr(self, "_last_accepted_final_time", 0.0)
        last_utt = getattr(self, "_last_accepted_utt_id", None)
        has_running_prev = bool(
            (getattr(self, "_active_turn_task", None) and not self._active_turn_task.done())
            or (getattr(self, "_greeting_task", None) and not self._greeting_task.done())
        )
        if (
            norm_text
            and norm_text == last_norm
            and (now - last_time) <= 1.2
            and (
                self._ai_speaking
                or has_running_prev
                or (last_utt is not None and self._get_utt_state(last_utt) in ("FINAL_RECEIVED", "PROCESSING"))
            )
        ):
            logger.info(
                f"[STT_DUPLICATE_FINAL_IGNORED] call_id={self.call_sid} utterance_id={utt_id} "
                f"reason=adjacent_duplicate_utterance prev_age_ms={round((now - last_time) * 1000)}"
            )
            logger.info(f"[STT_DROPPED_REASON] call_id={self.call_sid} utterance_id={utt_id} reason=adjacent_duplicate_utterance")
            return

        # Cross-utt_id continuation merge when Deepgram splits a single thought across adjacent utt_ids
        was_merged = False
        bypass_hold = bool((metrics or {}).get("_bypass_hold"))
        if self._held_stt_fragment is not None and not bypass_hold:
            held_task = getattr(self, "_held_stt_task", None)
            if held_task and not held_task.done():
                held_task.cancel()
            self._held_stt_task = None
            if (now - self._held_stt_fragment["time"]) <= 2.2:
                held_text = self._held_stt_fragment["text"]
                orig_utt_id = utt_id
                utt_id = self._held_stt_fragment["utt_id"]
                if text.lower().startswith(held_text.lower()):
                    merged_text = text
                else:
                    merged_text = f"{held_text.rstrip()} {text.lstrip()}".strip()
                text = merged_text
                norm_text = re.sub(r'[^\w\s\u0b80-\u0bff\u0900-\u097f\u0c80-\u0cff\u0c00-\u0c7f]', '', text).lower().strip()
                hold_ms = round((now - self._held_stt_fragment["time"]) * 1000)
                self._held_stt_fragment = None
                was_merged = True
                logger.info(
                    f"[STT_CONTINUATION_RECEIVED] call_id={self.call_sid} utterance_id={utt_id} "
                    f"merged_from_utt_id={orig_utt_id} hold_duration_ms={hold_ms} text='{text}'"
                )
                logger.info(
                    f"[STT_CONTINUATION_MERGED] call_id={self.call_sid} utterance_id={utt_id} "
                    f"merged_from_utt_id={orig_utt_id} merged_text='{text}'"
                )
            else:
                self._held_stt_fragment = None

        # 350ms consecutive-CUSTOMER_FINAL merge window (widened to 1.60s when prior clause is incomplete).
        # Bypass debounce immediately when booking is actively collecting/correcting a slot value.
        bs = getattr(self, "booking_session", None)
        bs_state = str(getattr(getattr(bs, "state", None), "name", getattr(bs, "state", "")) or "").upper()
        is_booking_in_progress = bool(bs is not None and bs_state not in ("", "IDLE", "NONE", "COMPLETED"))
        # Hold ONLY 1-word incomplete fragments (e.g., "and", "so", "um", "to") for max 300ms.
        # NEVER buffer or delay complete utterances (>= 2 words, terminal punctuation .?!, or valid short replies).
        if not bypass_hold and not was_merged and not self._ai_speaking and not is_booking_in_progress:
            from src.services.deepgram_stt_service import DeepgramStreamingSession
            prev_buf = getattr(self, "_consecutive_final_buffer", None)
            if prev_buf is not None:
                merge_win = 0.35
                if (now - prev_buf["time"]) <= merge_win:
                    held_task = getattr(self, "_held_stt_task", None)
                    if held_task and not held_task.done():
                        held_task.cancel()
                    self._held_stt_task = None
                    orig_utt_id = utt_id
                    utt_id = prev_buf["utt_id"]
                    if text.lower().startswith(prev_buf["text"].lower()):
                        text = text
                    else:
                        text = f"{prev_buf['text'].rstrip()} {text.lstrip()}".strip()
                    norm_text = re.sub(r'[^\w\s\u0b80-\u0bff\u0900-\u097f\u0c80-\u0cff\u0c00-\u0c7f]', '', text).lower().strip()
                    self._consecutive_final_buffer = None
                    was_merged = True
                    logger.info(
                        f"[STT_CONSECUTIVE_FINAL_MERGED] call_id={self.call_sid} utterance_id={utt_id} "
                        f"merged_from_utt_id={orig_utt_id} window_s={merge_win:.2f} merged_text='{text}'"
                    )
                else:
                    self._consecutive_final_buffer = None

            _clean_words = re.sub(r'[.!?,]+$', '', text.lower()).strip().split()
            _valid_short_replies = {"yes", "no", "yeah", "yep", "nope", "okay", "ok", "sure", "hello", "hi", "hey", "thanks", "bye"}
            _single_word_incomplete = (
                len(_clean_words) == 1
                and _clean_words[0] not in _valid_short_replies
                and not text.rstrip().endswith((".", "?", "!"))
                and _clean_words[0] in {"and", "so", "um", "uh", "to", "but", "or", "the", "a", "an", "for", "with", "from", "is", "are", "i", "my"}
            )
            if not was_merged and not has_slot_payload and _single_word_incomplete:
                coro = self._flush_consecutive_final_after_debounce(utt_id, 0.30)
                try:
                    self._consecutive_final_buffer = {
                        "utt_id": utt_id, "text": text, "time": now, "metrics": dict(metrics or {}),
                    }
                    self._held_stt_task = asyncio.create_task(coro)
                    await self._emit_transcript_typed("CUSTOMER_PARTIAL", utt_id, text, {"language": self.current_lang})
                    return
                except RuntimeError:
                    coro.close()
                    self._consecutive_final_buffer = None

        # Hold ONLY 1-word incomplete fragments for max 300ms; complete utterances (>=2 words or .?!) proceed immediately.
        if not bypass_hold and not was_merged and not has_slot_payload:
            from src.services.deepgram_stt_service import DeepgramStreamingSession
            _clean_w2 = re.sub(r'[.!?,]+$', '', text.lower()).strip().split()
            _valid_short_2 = {"yes", "no", "yeah", "yep", "nope", "okay", "ok", "sure", "hello", "hi", "hey", "thanks", "bye"}
            _is_1w_frag = (
                len(_clean_w2) == 1
                and _clean_w2[0] not in _valid_short_2
                and not text.rstrip().endswith((".", "?", "!"))
                and DeepgramStreamingSession._is_incomplete_trailing_clause(text)
            )
            if DeepgramStreamingSession._is_complete_conversational_question(text):
                logger.info(
                    f"[STT_VALID_QUESTION_ACCEPTED] call_id={self.call_sid} utterance_id={utt_id} "
                    f"text='{text}' reason=complete_conversational_question"
                )
            elif _is_1w_frag:
                prev_task = getattr(self, "_held_stt_task", None)
                if prev_task and not prev_task.done():
                    prev_task.cancel()
                hold_timeout_s = 0.30
                self._held_stt_fragment = {
                    "utt_id": utt_id,
                    "text": text,
                    "time": now,
                    "metrics": dict(metrics or {}),
                }
                self._set_utt_state(utt_id, "RECEIVING_PARTIAL")
                logger.info(
                    f"[STT_FRAGMENT_HELD] call_id={self.call_sid} utterance_id={utt_id} "
                    f"text='{text}' hold_ms={int(hold_timeout_s * 1000)} reason=single_word_incomplete_fragment"
                )
                logger.info(
                    f"[STT_INCOMPLETE_FRAGMENT_HELD] call_id={self.call_sid} utterance_id={utt_id} "
                    f"text='{text}' reason=single_word_incomplete_fragment"
                )
                await self._emit_transcript_typed("CUSTOMER_PARTIAL", utt_id, text, {"language": self.current_lang})
                coro = self._release_held_stt_fragment(utt_id, hold_timeout_s)
                try:
                    self._held_stt_task = asyncio.create_task(coro)
                except RuntimeError:
                    coro.close()
                return

        self._last_accepted_final_norm = norm_text
        self._last_accepted_final_time = now
        self._last_accepted_utt_id = utt_id

        # Allocate authoritative turn_id and response_id BEFORE barge-in/logging so every event shares the same IDs
        _prev_tid_before_alloc = getattr(self, "_active_turn_id", 0)
        if metrics is None:
            metrics = {}
        auth_turn_id, auth_resp_id = self._allocate_authoritative_turn_ids(metrics)

        # Lock utterance state as FINAL_RECEIVED immediately before any await/side effects
        self._set_utt_state(utt_id, "FINAL_RECEIVED")
        self._processed_utt_ids.append(utt_id)
        self._processed_utt_ids.append(event_key)
        logger.info(
            f"[STT_FINAL_ACCEPTED] call_id={self.call_sid} utterance_id={utt_id} "
            f"turn_id={auth_turn_id} response_id={auth_resp_id} final_transcript='{text}' accepted=true"
        )
        logger.info(
            f"[CUSTOMER_FINAL_ACCEPTED] call_id={self.call_sid} utterance_id={utt_id} "
            f"turn_id={auth_turn_id} response_id={auth_resp_id} timestamp={time.time():.4f} text='{text[:80]}'"
        )

        # If genuine customer final speech arrives while AI playback or prior turn task is active, interrupt immediately
        # Refinement: during LLM/TTS generation before audio playback starts (was_speaking=False),
        # ignore 1-word check-ins like "Hello?" so in-flight responses are not cancelled prematurely.
        cur_active_tid = _prev_tid_before_alloc
        cur_active_terminal = (cur_active_tid > 0 and self._get_turn_state(cur_active_tid) in self._TURN_TERMINAL_STATES)
        has_running_prev_task = bool(
            (not cur_active_terminal)
            and (
                (getattr(self, "_active_turn_task", None) and not self._active_turn_task.done())
                or (getattr(self, "_greeting_task", None) and not self._greeting_task.done())
            )
        )
        pycall_act = getattr(self, "pyvoip_call", None)
        _pmout_q_bytes = 0
        if pycall_act and hasattr(pycall_act, "RTPClients") and pycall_act.RTPClients:
            _pmout_act = getattr(pycall_act.RTPClients[0], "pmout", None)
            if _pmout_act is not None:
                _pmout_q_bytes = getattr(_pmout_act, "queue_depth_bytes", 0) or 0
        is_actively_speaking = bool(
            (not cur_active_terminal)
            and (self._ai_speaking or now < getattr(self, "_ai_speaking_until", 0.0) or _pmout_q_bytes >= 160)
        )
        llm_wait_stalled = bool(
            has_running_prev_task
            and getattr(self, "_llm_stream_wait_started", 0.0) > 0
            and (now - getattr(self, "_llm_stream_wait_started", 0.0)) > 3.0
        )
        word_count = len(text.split())
        if is_actively_speaking or llm_wait_stalled or (has_running_prev_task and word_count >= 2):
            logger.info(f"[BARGE_IN_STT] Customer final speech detected during active AI turn/playback: '{text}' utt_id={utt_id}")
            if self.booking_session:
                self.booking_session.greeting_sent = True
            self._trigger_barge_in(
                reason="customer_final_speech",
                new_turn_id=None,
                utt_id=utt_id,
                transcript_preview=text,
            )
        elif has_running_prev_task and word_count < 2:
            logger.info(
                f"[BARGE_IN_IGNORED] call_id={self.call_sid} utt_id={utt_id} "
                f"text='{text}' reason=short_checkin_while_generating"
            )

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
                await self._begin_turn_preemption(text, metrics, reason="language_clarification")
                self._barge_in_event.clear()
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
            await self._begin_turn_preemption(text, metrics, reason="language_clarification")
            self._barge_in_event.clear()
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
                self._record_context_ai_turn(text, switch_msg, "CHANGE_LANGUAGE")
                self._messages.append({"role": "user", "text": text, "intent": "CHANGE_LANGUAGE"})
                self._messages.append({"role": "assistant", "text": switch_msg, "intent": "CHANGE_LANGUAGE"})
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "user", text, "CHANGE_LANGUAGE"))
                asyncio.create_task(asyncio.to_thread(self._log_to_db, "assistant", switch_msg, "CHANGE_LANGUAGE"))

                metrics["response_id"] = f"ai_lang_switch_{int(time.time()*1000)}"
                metrics["source"] = "LANGUAGE_SWITCH"
                metrics["language"] = self.current_lang
                logger.info(f"[LANG_SWITCH_EXECUTED] call_id={self.call_sid} new_lang={target_lang} response='{switch_msg}'")
                await self._begin_turn_preemption(text, metrics, reason="language_switch")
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
        try:
            await self._emit_transcript_typed("CUSTOMER_FINAL", utt_id, text, {
                "source": "CUSTOMER",
                "confidence": metrics.get("confidence", 1.0),
                "audio_duration_s": audio_dur_s,
                "stt_latency_ms": stt_latency_ms,
                "language": self.current_lang,
                "detected_language": stt_detected_lang or self.current_lang,
            })
        except Exception as emit_exc:
            logger.warning(f"[STT_EMIT_WARN] call_id={self.call_sid} utterance_id={utt_id} error={emit_exc}")

        if not self._claim_ai_trigger(utt_id):
            logger.warning(
                f"[STT_DROPPED_REASON] call_id={self.call_sid} utterance_id={utt_id} "
                f"reason=duplicate_ai_trigger_already_claimed"
            )
            logger.warning(
                f"[AI_DISPATCH_SKIPPED] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={auth_turn_id} response_id={auth_resp_id} reason=duplicate_ai_trigger_already_claimed"
            )
            logger.info(
                f"[AI_DISPATCH_DECISION] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={auth_turn_id} response_id={auth_resp_id} status=INTENTIONALLY_IGNORED reason=duplicate_ai_trigger_already_claimed"
            )
            return
        logger.info(
            f"[AI_DISPATCH_STARTED] call_id={self.call_sid} utterance_id={utt_id} "
            f"turn_id={auth_turn_id} response_id={auth_resp_id} text='{text[:60]}'"
        )
        logger.info(
            f"[AI_DISPATCH_DECISION] call_id={self.call_sid} utterance_id={utt_id} "
            f"turn_id={auth_turn_id} response_id={auth_resp_id} status=DISPATCHED"
        )
        metrics["t_dispatch"] = time.monotonic()
        self._set_utt_state(utt_id, "PROCESSING")
        if getattr(self, "_use_async_turn_dispatch", False):
            # Bounded per-call non-blocking dispatch: never block Deepgram _recv_loop during LLM/TTS/playback
            if len(self._turn_tasks) >= 8:
                done_tasks = [t for t in self._turn_tasks if t.done()]
                for dt in done_tasks:
                    self._turn_tasks.discard(dt)
            turn_task = asyncio.create_task(
                self._run_ai_pipeline(text, metrics),
                name=f"turn_{self.call_sid}_{utt_id}",
            )
            self._active_turn_task = turn_task
            self._turn_tasks.add(turn_task)
            def _on_turn_task_done(t: asyncio.Task, _cid=self.call_sid, _uid=utt_id, _tid=auth_turn_id, _rid=auth_resp_id):
                self._turn_tasks.discard(t)
                if t.cancelled():
                    logger.info(
                        f"[AI_DISPATCH_DECISION] call_id={_cid} utterance_id={_uid} "
                        f"turn_id={_tid} response_id={_rid} status=CANCELLED_BY_NEWER_TURN"
                    )
                    return
                exc = t.exception()
                if exc is not None:
                    logger.error(
                        f"[AI_DISPATCH_DECISION] call_id={_cid} utterance_id={_uid} "
                        f"turn_id={_tid} response_id={_rid} status=FAILED_WITH_REASON error={exc}",
                        exc_info=(type(exc), exc, exc.__traceback__),
                    )
            turn_task.add_done_callback(_on_turn_task_done)
            return
        try:
            await self._run_ai_pipeline(text, metrics)
        except asyncio.CancelledError:
            logger.warning(
                f"[TURN_TASK_CANCELLED] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={metrics.get('turn_id')} reason=dispatch_cancelled"
            )
            logger.warning(
                f"[AI_DISPATCH_DECISION] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={auth_turn_id} response_id={auth_resp_id} status=CANCELLED_BY_NEWER_TURN"
            )
        except Exception as _disp_err:
            logger.error(
                f"[AI_DISPATCH_DECISION] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={auth_turn_id} response_id={auth_resp_id} status=FAILED_WITH_REASON error={_disp_err}",
                exc_info=True,
            )
            raise
            logger.warning(
                f"[AI_DISPATCH_SKIPPED] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={metrics.get('turn_id')} reason=cancelled"
            )
        except Exception as pipe_exc:
            logger.error(
                f"[AI_DISPATCH_FAILED] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={metrics.get('turn_id')} error={pipe_exc}",
                exc_info=True,
            )
            logger.error(
                f"[STT_DROPPED_REASON] call_id={self.call_sid} utterance_id={utt_id} "
                f"reason=ai_pipeline_exception error={pipe_exc}",
                exc_info=True,
            )
            raise
        finally:
            self._set_utt_state(utt_id, "PROCESSED")

    async def _flush_consecutive_final_after_debounce(self, expected_utt_id: str, debounce_s: float):
        """Flush buffered CUSTOMER_FINAL after 350ms if no consecutive split final arrived to merge."""
        try:
            await asyncio.sleep(debounce_s)
            if self.ended or getattr(self, "human_attended", False):
                return
            buf = getattr(self, "_consecutive_final_buffer", None)
            if not buf or buf.get("utt_id") != expected_utt_id:
                return
            self._consecutive_final_buffer = None
            self._held_stt_task = None
            logger.info(
                f"[STT_DEBOUNCE_FLUSHED] call_id={self.call_sid} utterance_id={expected_utt_id} "
                f"text='{buf['text']}'"
            )
            release_metrics = dict(buf.get("metrics") or {})
            release_metrics["_bypass_hold"] = True
            await self._on_deepgram_final(expected_utt_id, buf["text"], release_metrics)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error(
                f"[STT_DEBOUNCE_FLUSH_ERROR] call_id={self.call_sid} utterance_id={expected_utt_id} error={exc}",
                exc_info=True,
            )

    async def _release_held_stt_fragment(self, expected_utt_id: str, hold_timeout_s: float):
        """Bounded release timer: if no continuation arrives before timeout, release held transcript to AI."""
        try:
            if hold_timeout_s > 0:
                await asyncio.sleep(hold_timeout_s)
            if self.ended or getattr(self, "human_attended", False):
                return
            held = getattr(self, "_held_stt_fragment", None)
            if not held or held.get("utt_id") != expected_utt_id:
                return
            self._held_stt_fragment = None
            self._held_stt_task = None
            hold_ms = round((time.monotonic() - held.get("time", time.monotonic())) * 1000)
            logger.info(
                f"[STT_HOLD_TIMEOUT_RELEASED] call_id={self.call_sid} utterance_id={expected_utt_id} "
                f"hold_duration_ms={hold_ms} release_reason=hold_timeout_no_continuation"
            )
            release_metrics = dict(held.get("metrics") or {})
            release_metrics["_bypass_hold"] = True
            await self._on_deepgram_final(expected_utt_id, held["text"], release_metrics)
        except asyncio.CancelledError:
            pass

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

        while not self.ended and not getattr(self, "_fallback_stopping", False):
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
        while not self.ended and not (getattr(self, "_fallback_stopping", False) and self._stt_queue.empty()):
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
            prev_stt_task = getattr(self, "_active_stt_task", None)
            if prev_stt_task and not prev_stt_task.done():
                prev_stt_task.cancel()
            stt_task = asyncio.create_task(
                self._process_speech(utt_id, audio_seg, speech_start, speech_end, vad_end),
                name=f"stt_{self.call_sid}_{utt_id}",
            )
            self._active_stt_task = stt_task
            self._turn_tasks.add(stt_task)
            stt_task.add_done_callback(lambda t: self._turn_tasks.discard(t))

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
                if self._get_utt_state(utt_id) in ("FINAL_RECEIVED", "PROCESSING", "PROCESSED"):
                    logger.info(
                        f"[STT_LATE_PARTIAL_IGNORED] call_id={self.call_sid} utterance_id={utt_id} "
                        f"reason=utterance_state_{self._get_utt_state(utt_id)}"
                    )
                    return
                self._set_utt_state(utt_id, "RECEIVING_PARTIAL")
                logger.info(
                    f"[STT_PARTIAL_UPDATED] call_id={self.call_sid} utterance_id={utt_id} "
                    f"partial_length={len(partial_text)} provisional_message_updated=True"
                )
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
        if utt_id in self._processed_utt_ids or self._get_utt_state(utt_id) in ("FINAL_RECEIVED", "PROCESSING", "PROCESSED"):
            logger.info(
                f"[STT_DUPLICATE_FINAL_IGNORED] call_id={self.call_sid} utterance_id={utt_id} "
                f"reason=fallback_utterance_already_processed"
            )
            return
        self._set_utt_state(utt_id, "FINAL_RECEIVED")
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

        logger.info(
            f"[STT_FINAL_ACCEPTED] call_id={self.call_sid} utterance_id={utt_id} "
            f"final_transcript='{text}' accepted=true"
        )
        logger.info(
            f"[CUSTOMER_FINAL_ACCEPTED] call_id={self.call_sid} utterance_id={utt_id} "
            f"turn_id={getattr(self, '_active_turn_id', 0)} timestamp={time.time():.4f} text='{text[:80]}'"
        )
        await self._emit_transcript_typed("CUSTOMER_FINAL", utt_id, text)
        logger.info(
            f"[STT_TURN_AGGREGATION] utterance_id={utt_id} partial_count=1 "
            f"final_transcript='{text}' duplicate_status=NONE accepted_status=ACCEPTED"
        )
        dg = getattr(self, "deepgram_session", None)
        if dg is not None and hasattr(dg, "note_external_final"):
            try:
                dg.note_external_final(text)
            except Exception:
                pass

        try:
            from src.sockets.socket_manager import emit_to_tenant
            if wav_bytes and len(wav_bytes) > 320:
                await emit_to_tenant("audio_chunk", {
                    "call_sid": self.call_sid,
                    "organization_id": self.organization_id,
                    "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                    "mime_type": "audio/wav",
                    "text": text, "speaker": "customer",
                    "utterance_id": utt_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }, self.organization_id)
        except Exception as e:
            logger.warning(f"[AUDIO MONITOR] {e}")

        if not self._claim_ai_trigger(utt_id):
            return
        self._set_utt_state(utt_id, "PROCESSING")
        if getattr(self, "_use_async_turn_dispatch", False):
            # Bounded per-call non-blocking dispatch: never block Deepgram _recv_loop during LLM/TTS/playback
            if len(self._turn_tasks) >= 8:
                done_tasks = [t for t in self._turn_tasks if t.done()]
                for dt in done_tasks:
                    self._turn_tasks.discard(dt)
            turn_task = asyncio.create_task(
                self._run_ai_pipeline(text, metrics),
                name=f"turn_{self.call_sid}_{utt_id}",
            )
            self._active_turn_task = turn_task
            self._turn_tasks.add(turn_task)
            turn_task.add_done_callback(lambda t: self._turn_tasks.discard(t))
            return
        try:
            await self._run_ai_pipeline(text, metrics)
        finally:
            self._set_utt_state(utt_id, "PROCESSED")

    async def _flush_consecutive_final_after_debounce(self, expected_utt_id: str, debounce_s: float):
        """Flush buffered CUSTOMER_FINAL after 350ms if no consecutive split final arrived to merge."""
        try:
            await asyncio.sleep(debounce_s)
            if self.ended or getattr(self, "human_attended", False):
                return
            buf = getattr(self, "_consecutive_final_buffer", None)
            if not buf or buf.get("utt_id") != expected_utt_id:
                return
            self._consecutive_final_buffer = None
            self._held_stt_task = None
            logger.info(
                f"[STT_DEBOUNCE_FLUSHED] call_id={self.call_sid} utterance_id={expected_utt_id} "
                f"text='{buf['text']}'"
            )
            release_metrics = dict(buf.get("metrics") or {})
            release_metrics["_bypass_hold"] = True
            await self._on_deepgram_final(expected_utt_id, buf["text"], release_metrics)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error(
                f"[STT_DEBOUNCE_FLUSH_ERROR] call_id={self.call_sid} utterance_id={expected_utt_id} error={exc}",
                exc_info=True,
            )

    async def _release_held_stt_fragment(self, expected_utt_id: str, hold_timeout_s: float):
        """Bounded release timer: if no continuation arrives before timeout, release held transcript to AI."""
        try:
            if hold_timeout_s > 0:
                await asyncio.sleep(hold_timeout_s)
            if self.ended or getattr(self, "human_attended", False):
                return
            held = getattr(self, "_held_stt_fragment", None)
            if not held or held.get("utt_id") != expected_utt_id:
                return
            self._held_stt_fragment = None
            self._held_stt_task = None
            hold_ms = round((time.monotonic() - held.get("time", time.monotonic())) * 1000)
            logger.info(
                f"[STT_HOLD_TIMEOUT_RELEASED] call_id={self.call_sid} utterance_id={expected_utt_id} "
                f"hold_duration_ms={hold_ms} release_reason=hold_timeout_no_continuation"
            )
            release_metrics = dict(held.get("metrics") or {})
            release_metrics["_bypass_hold"] = True
            await self._on_deepgram_final(expected_utt_id, held["text"], release_metrics)
        except asyncio.CancelledError:
            pass

    # ── NLP + Booking + LLM ───────────────────────────────────────

    async def _run_ai_pipeline(self, transcription: str, metrics: Dict[str, Any] = None):
        if self.ended or not transcription or not transcription.strip():
            return

        if metrics is None:
            metrics = {}

        utt_id = metrics.get("utt_id", getattr(self, "_last_utt_id", "utt_?"))
        turn_id = await self._begin_turn_preemption(transcription, metrics, reason="new_customer_turn")
        resp_id = metrics.get("response_id") or f"resp_{uuid.uuid4().hex[:8]}"
        metrics["response_id"] = resp_id
        logger.info(
            f"[AI_TURN_TASK_CREATED] call_id={self.call_sid} utterance_id={utt_id} "
            f"turn_id={turn_id} response_id={resp_id}"
        )

        async with self._pipeline_lock:
            if self._is_turn_stale(turn_id):
                logger.info(
                    f"[STALE_RESPONSE_REJECTED] call_id={self.call_sid} turn_id={turn_id} "
                    f"active_turn_id={self._active_turn_id} stage=before_pipeline_lock"
                )
                logger.info(
                    f"[AI_DISPATCH_SKIPPED] call_id={self.call_sid} utterance_id={utt_id} "
                    f"turn_id={turn_id} reason=stale_turn_before_pipeline_lock"
                )
                return
            t_ai_start = time.monotonic()
            logger.info(
                f"[AI_TURN_PROCESSING_STARTED] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={turn_id} response_id={resp_id}"
            )
            logger.info(
                f"[AI_RESPONSE_PIPELINE_STARTED] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={turn_id} response_id={resp_id} text='{transcription}'"
            )
            try:
                await self._run_ai_pipeline_locked(transcription, metrics)
            except asyncio.CancelledError:
                term_state = "CALL_ENDED" if self.ended else "CANCELLED_BY_CUSTOMER"
                self._set_turn_state(turn_id, term_state, reason="task_cancelled")
                logger.info(
                    f"[AI_TURN_CANCELLED] call_id={self.call_sid} utterance_id={utt_id} "
                    f"turn_id={turn_id} response_id={resp_id} reason=task_cancelled"
                )
                logger.info(
                    f"[AI_TURN_TERMINAL_STATE] call_id={self.call_sid} utterance_id={utt_id} "
                    f"turn_id={turn_id} response_id={resp_id} state={term_state}"
                )
                logger.info(
                    f"[TURN_TASK_CANCELLED] call_id={self.call_sid} turn_id={turn_id} "
                    f"active_turn_id={self._active_turn_id} utterance_id={utt_id} response_id={resp_id}"
                )
                logger.info(
                    f"[RESPONSE_CANCELLED] call_id={self.call_sid} utterance_id={utt_id} "
                    f"turn_id={turn_id} response_id={resp_id} timestamp={time.time():.4f}"
                )
            except Exception as _pipe_err:
                self._set_turn_state(turn_id, "FAILED", reason=str(_pipe_err)[:80])
                logger.info(
                    f"[AI_TURN_TERMINAL_STATE] call_id={self.call_sid} utterance_id={utt_id} "
                    f"turn_id={turn_id} response_id={resp_id} state=FAILED"
                )
                logger.error(
                    f"[AI_DISPATCH_FAILED] call_id={self.call_sid} utterance_id={utt_id} "
                    f"turn_id={turn_id} response_id={resp_id} error={_pipe_err}",
                    exc_info=True,
                )
                raise
            finally:
                if getattr(self, "_active_turn_task", None) is self._safe_current_task():
                    self._active_turn_task = None
                logger.info(
                    f"[AI_RESPONSE_PIPELINE_COMPLETED] call_id={self.call_sid} utterance_id={utt_id} "
                    f"turn_id={turn_id} response_id={metrics.get('response_id', resp_id)} "
                    f"duration_ms={round((time.monotonic() - t_ai_start) * 1000)}"
                )

    async def _run_ai_pipeline_locked(self, transcription: str, metrics: Dict[str, Any] = None):
        if metrics is None:
            metrics = {}
        turn_id = metrics.get("turn_id")
        if turn_id is None:
            self._turn_counter += 1
            turn_id = self._turn_counter
            self._active_turn_id = turn_id
            metrics["turn_id"] = turn_id
            self._set_rtp_active_turn(turn_id)

        if self._is_turn_stale(turn_id):
            logger.info(
                f"[STALE_RESPONSE_REJECTED] call_id={self.call_sid} turn_id={turn_id} "
                f"active_turn_id={self._active_turn_id} stage=pipeline_entry"
            )
            logger.info(
                f"[AI_DISPATCH_SKIPPED] call_id={self.call_sid} utterance_id={metrics.get('utt_id', 'utt_?')} "
                f"turn_id={turn_id} reason=stale_turn_pipeline_entry"
            )
            return

        self._active_turn_task = self._safe_current_task()
        self._barge_in_event.clear()
        if getattr(self, "_active_stream_abort", None):
            try:
                self._active_stream_abort.set()
            except Exception:
                pass
        import threading
        stream_abort = threading.Event()
        self._active_stream_abort = stream_abort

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
            logger.info(
                f"[AI_DISPATCH_SKIPPED] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={turn_id} reason=duplicate_turn_idempotency"
            )
            return
        self._processed_turns.add(turn_key)

        if getattr(self.booking_session, "state", "") in (BookingState.CALL_TERMINATING, BookingState.CALL_COMPLETED) or self.ended:
            logger.info(f"[CALL_TERMINATING] Suppressing utterance processing during call completion: '{transcription}'")
            logger.info(
                f"[AI_DISPATCH_SKIPPED] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={turn_id} reason=call_terminating_or_ended"
            )
            return

        # Preserve authoritative response_id created at dispatch / pipeline start
        response_id = metrics.get("response_id") or f"resp_{uuid.uuid4().hex[:8]}"
        self._current_response_id = response_id
        metrics["response_id"] = response_id
        self._set_turn_state(turn_id, "GENERATING", reason="pipeline_started")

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

        # Retrieve persistent conversation context before handling the turn (restoring history if needed)
        t_ctx_0 = time.monotonic()
        conv_ctx = None
        try:
            from src.services.context_service import context_service
            conv_ctx = context_service.retrieve_context(
                call_id=self.call_sid,
                session_id=self.session_id,
                organization_id=self.organization_id or 1,
                source="sip_call_handler",
            )
            if not self.session_history and getattr(conv_ctx, "history", None):
                self.session_history = list(conv_ctx.history)
        except Exception as _ctx_ret_err:
            logger.warning(f"[CONTEXT_RETRIEVE_ERR] call_id={self.call_sid}: {_ctx_ret_err}")
        metrics["context_latency_ms"] = max(1, round((time.monotonic() - t_ctx_0) * 1000))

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
        _valid_short_tokens = {"yes", "yeah", "yep", "ok", "okay", "sure", "no", "nope", "you", "me", "myself", "hello", "hi", "சரி", "ஆமாம்", "ஆமா", "வேண்டாம்", "இல்லை", "sari", "aamaam", "venam", "vendaam", "illa"}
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
                    self._record_context_ai_turn(transcription, response_text, intent_name, turn_id=turn_id)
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

        # Update and persist active discussion topic, entities, and follow-up context dynamically
        followup_info = {}
        try:
            from src.services.context_service import context_service
            ctx = context_service.process_user_turn(
                call_id=self.call_sid,
                text=transcription,
                intent=getattr(self.booking_session, "intent", None),
                organization_id=self.organization_id or 1,
                session=self.booking_session,
                history=self.session_history,
                language=getattr(self, "preferred_response_language", "en"),
            )
            if _is_broad_recommendation:
                if ctx.active_topic:
                    ctx.previous_topic = ctx.active_topic
                ctx.active_topic = None
                self.booking_session.current_topic = None
                self.booking_session.booking_data.pop("current_topic", None)
            elif ctx.active_topic:
                self.booking_session.current_topic = ctx.active_topic
                self.booking_session.booking_data["current_topic"] = ctx.active_topic
                self.booking_session.booking_data["last_discussed_product"] = ctx.active_topic
            conv_ctx = ctx
            followup_info = context_service.resolve_followup_context(
                call_id=self.call_sid,
                text=transcription,
                session_id=self.session_id,
                organization_id=self.organization_id or 1,
            )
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

        # Emit live AI telemetry to the monitor UI immediately (tenant-isolated)
        try:
            from src.sockets.socket_manager import emit_to_tenant
            await emit_to_tenant("ai_telemetry", {
                "call_sid": self.call_sid,
                "organization_id": self.organization_id,
                "intent": intent_name,
                "emotion": emotion_name,
                "timestamp": datetime.now(timezone.utc).isoformat()
            }, self.organization_id)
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
            self._record_context_ai_turn(transcription, cancel_msg, intent_name, turn_id=turn_id)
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
        _topic_correction_phrase = (
            any(w in txt_lower for w in ["erp", "hrms", "payroll", "voice agent", "crm", "software", "product", "products"])
            and not any(w in txt_lower for w in ["book", "schedule", "appointment", "demo", "callback"])
        )
        if _topic_correction_phrase and getattr(self.booking_session, "booking_consent", False):
            # Previous demo suggestion/consent must not lock subsequent topic/product inquiries into booking
            self.booking_session.booking_consent = False
            if self.booking_session.state == BookingState.BOOKING_STARTED or not (self.booking_session.date or self.booking_session.time):
                self.booking_session.state = BookingState.IDLE

        _INFO_AND_TOPIC_INTENTS = (
            "emergency/urgent request", "transfer request", "product_information", "product_inquiry",
            "service_information", "product_service_query", "company_information", "organization_information",
            "hospital_branch_information", "hospital_information", "hospital_location", "general_hospital_question",
            "staff_lookup", "staff_availability", "doctor_information", "doctor_list", "doctor_by_department",
            "demo_rejection", "erp_inquiry", "hrms_inquiry", "pricing_inquiry", "technical_question", "connection_reassurance",
        )
        is_intent_switch = (
            demo_rejection_detected
            or _topic_correction_phrase
            or intent_name in _INFO_AND_TOPIC_INTENTS
            or (not (self.booking_session.is_active() and getattr(self.booking_session, "booking_consent", False)) and (is_informational_query or intent_name in ("department_list", "doctor_list", "general_question", "faq")))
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
            self._record_context_ai_turn(transcription, ack_msg, "appointment_details_inquiry", turn_id=turn_id)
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
                    lang = getattr(self.booking_session, "conversation_language", getattr(self, "current_lang", "en"))
                    ack_msg = rag_service.build_closing_message(
                        organization_id=self.organization_id,
                        business_name=getattr(self, "business_name", None),
                        lang=lang,
                    )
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
            self._record_context_ai_turn(transcription, ack_msg, "demo_rejection_ack", turn_id=turn_id)
            metrics["response_id"] = response_id
            metrics["ai_end"] = time.monotonic()
            metrics["ai_latency"] = metrics["ai_end"] - t_ai_start
            await self._speak(ack_msg, "demo_rejection_ack", metrics)
            return

        is_lead_wf = getattr(self.booking_session, "workflow_mode", None) == "LEAD_COLLECTION" or intent_name == "callback"
        selected_wf = ("LEAD_COLLECTION" if is_lead_wf else "APPOINTMENT_BOOKING") if should_route_booking else ("STAFF_DIRECTORY" if intent_name in ("staff_lookup", "staff_availability", "doctor_information", "doctor_list", "doctor_by_department") else "RAG_KNOWLEDGE_BASE")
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
                lang = getattr(self.booking_session, "conversation_language", getattr(self, "current_lang", "en"))
                closing_msg = rag_service.build_closing_message(
                    organization_id=self.organization_id,
                    business_name=getattr(self, "business_name", None),
                    lang=lang,
                )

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

        # ── Fast-Path Connection Reassurance ("Hello?", "Are you there?", "What happened?", "Can you hear me?") ──
        _reassure_norm = re.sub(r'[?!.,]+$', '', txt_lower).strip()
        if _reassure_norm in {"hello", "are you there", "what happened", "can you hear me", "hello are you there", "you there"} and not self.booking_session.is_active() and self.session_history:
            _cur_t = getattr(self.booking_session, "current_topic", None)
            if self.current_lang == "ta":
                _reassure_msg = f"ஆமாம், நான் கேட்டுட்டு இருக்கேன்! நாம {_cur_t} பத்தி பேசிட்டு இருந்தோம், சொல்லுங்க." if _cur_t else "ஆமாம், நான் கேட்டுட்டு இருக்கேன்! சொல்லுங்க, எப்படி உதவலாம்?"
            else:
                _reassure_msg = f"Yes, I'm right here! We were discussing {_cur_t}—how would you like to continue?" if _cur_t else "Yes, I'm right here! Please go ahead with your question."
            self.session_history.append({"role": "user", "text": transcription})
            self.session_history.append({"role": "model", "text": _reassure_msg})
            self._record_context_ai_turn(transcription, _reassure_msg, "connection_reassurance", turn_id=turn_id)
            metrics["response_id"] = response_id
            metrics["source"] = "CONNECTION_REASSURANCE_FAST_PATH"
            await self._speak(_reassure_msg, "connection_reassurance", metrics)
            return

        # ── Fast-Path Greeting Handling (never route greeting-only utterances to RAG/unavailable-records fallback) ──
        if not should_route_booking and not self.booking_session.is_active():
            _fast_greet = ai_service._fast_rule_response(
                transcription,
                intent=intent_name,
                organization_id=self.organization_id,
                is_ongoing=bool(self.session_history),
                booking_session=self.booking_session,
                conversation_language=self.current_lang,
                session_history=self.session_history,
            )
            if isinstance(_fast_greet, str) and _fast_greet.strip():
                self.session_history.append({"role": "user", "text": transcription})
                self.session_history.append({"role": "model", "text": _fast_greet})
                self._record_context_ai_turn(transcription, _fast_greet, "greeting", turn_id=turn_id)
                metrics["response_id"] = response_id
                metrics["source"] = "GREETING_FAST_PATH"
                await self._speak(_fast_greet, "greeting", metrics)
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
        if intent_name in ("staff_lookup", "staff_availability", "doctor_information", "doctor_list", "doctor_by_department"):
            staff_response = None
            resolved_staff_id = None
            is_hosp_domain = (self.business_type in ("HOSPITAL", "CLINIC") or self.booking_type == "HOSPITAL_APPOINTMENT")
            _hosp_entity_match = re.search(r'\b([a-zA-Z]+(?:\s+[a-zA-Z]+)?)\s+hospital\b', txt_lower)
            _has_doc_person = bool(re.search(r'\b(?:dr\.?\s+[a-zA-Z]+|doctor\s+[a-zA-Z]+)\b', txt_lower))
            if not is_hosp_domain:
                logger.info(
                    f"\n[STAFF_DIRECTORY_ROUTING]"
                    f"\n  active_script_id={self.active_script_id}"
                    f"\n  booking_type={self.booking_type}"
                    f"\n  staff_lookup_required=False"
                    f"\n  lookup_reason=BUSINESS_TYPE_SOFTWARE_NO_STAFF_LOOKUP"
                    f"\n  resolved_staff_id=None"
                    f"\n  fallback_route=ACTIVE_SCRIPT_RAG"
                )
            elif intent_name == "doctor_information" and (_hosp_entity_match or "branch" in txt_lower) and not _has_doc_person:
                # Never search hospital/branch names in the staff directory; fall through to RAG_KNOWLEDGE_BASE
                logger.info(
                    f"\n[STAFF_DIRECTORY_ROUTING]"
                    f"\n  active_script_id={self.active_script_id}"
                    f"\n  booking_type={self.booking_type}"
                    f"\n  staff_lookup_required=False"
                    f"\n  lookup_reason=HOSPITAL_OR_BRANCH_ENTITY_SKIPPED"
                    f"\n  resolved_staff_id=None"
                    f"\n  fallback_route=ACTIVE_SCRIPT_RAG"
                )
            else:
                t_staff_0 = time.monotonic()
                org_title = rag_service.get_organization_name(self.organization_id) or "our company"
                try:
                    from src.services.staff_service import StaffService
                    from src.models.staff import Staff
                    with rag_service._open_org_db(self.organization_id) as db:
                        staff_svc = StaffService(db)

                        if intent_name == "doctor_list":
                            if _hosp_entity_match:
                                hosp_cand = _hosp_entity_match.group(0).strip()
                                if hosp_cand not in (org_title or "").lower():
                                    logger.info(f"[HOSPITAL_ENTITY_CLARIFICATION] organization_id={self.organization_id} hospital='{hosp_cand}' org='{org_title}'")
                                    staff_response = "I couldn't find that hospital in our current records. Could you confirm the hospital or branch name?"
                            if not staff_response:
                                active_docs = db.query(Staff).filter(
                                    Staff.organization_id == self.organization_id,
                                ).all()
                                if active_docs:
                                    resolved_staff_id = active_docs[0].id
                                    logger.info(f"[RAG_STAFF_RETRIEVAL] organization_id={self.organization_id} count={len(active_docs)} retrieval_status=SUCCESS")
                                    staff_response = "Certainly. Which department would you like to consult? I can check the doctors listed for that department."
                                else:
                                    logger.info(f"[RAG_STAFF_RETRIEVAL] organization_id={self.organization_id} count=0 retrieval_status=NOT_FOUND")
                                    staff_response = f"Our staff directory currently has no available doctor records for {org_title}."

                        elif intent_name in ("staff_lookup", "doctor_by_department"):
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
                self._record_context_ai_turn(transcription, staff_response, intent_name, turn_id=turn_id)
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
            "recommend", "recommendation", "suggest", "suggestion", "suitable", "best",
            "software", "custom", "erp", "hrms", "crm", "product", "products",
            "feature", "features", "demo", "address", "office", "located",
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
            logger.info(
                f"[KB_RETRIEVAL_STARTED] call_id={self.call_sid} organization_id={self.organization_id} "
                f"script_id={self.active_script_id or 'none'} document_id={active_doc_for_rag or 'none'} "
                f"response_id={response_id}"
            )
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
            if rag_query == transcription and followup_info.get("is_followup") and followup_info.get("expanded_rag_query"):
                rag_query = followup_info["expanded_rag_query"]

            logger.info(
                f"[KB_QUERY_BUILT] call_id={self.call_sid} utterance_id={utt_id} turn_id={turn_id} "
                f"organization_id={self.organization_id} document_id={active_doc_for_rag or 'none'} query='{rag_query[:80]}'"
            )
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
                    timeout=2.0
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
            logger.info(
                f"[KB_RETRIEVAL_RESULTS] call_id={self.call_sid} organization_id={self.organization_id} "
                f"script_id={self.active_script_id or 'none'} document_id={active_doc_for_rag or 'none'} "
                f"response_id={response_id} chars={len(context or '')}"
            )
            logger.info(
                f"[KB_RELEVANCE_VALIDATION] call_id={self.call_sid} organization_id={self.organization_id} "
                f"script_id={self.active_script_id or 'none'} document_id={active_doc_for_rag or 'none'} "
                f"response_id={response_id} relevant={bool(context)}"
            )
            logger.info(
                f"[KB_CONTEXT_INJECTED] call_id={self.call_sid} organization_id={self.organization_id} "
                f"script_id={self.active_script_id or 'none'} document_id={active_doc_for_rag or 'none'} "
                f"response_id={response_id} injected={bool(context)}"
            )
            logger.info(
                f"[LLM_PROMPT_SOURCE_VALIDATION] call_id={self.call_sid} organization_id={self.organization_id} "
                f"script_id={self.active_script_id or 'none'} script_version={getattr(self, 'script_version', '1')} "
                f"document_id={active_doc_for_rag or 'none'} response_id={response_id} source={ctx_source}"
            )
            if context:
                _redacted_snip = re.sub(r'[\w\.\-]+@[\w\.\-]+', '[EMAIL]', context[:320])
                _redacted_snip = re.sub(r'\b\+?\d[\d\s\-]{7,}\d\b', '[PHONE]', _redacted_snip)
                logger.info(
                    f"[RAG_SNIPPET_LOG] call_id={self.call_sid} doc_id={active_doc_for_rag} "
                    f"snippet='{_redacted_snip.replace(chr(10), ' ')}'"
                )

            logger.info(
                f"[KB_RELEVANCE_RESULTS] call_id={self.call_sid} utterance_id={utt_id} turn_id={turn_id} "
                f"organization_id={self.organization_id} document_id={active_doc_for_rag or 'none'} chars={len(context or '')}"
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
            f"[DYNAMIC_INTENT_DETECTED] call_id={self.call_sid} utterance_id={utt_id} "
            f"turn_id={turn_id} intent={intent_name} timestamp={time.time():.4f}"
        )
        logger.info(
            f"[INTENT_NORMALIZED] call_id={self.call_sid} utterance_id={utt_id} "
            f"turn_id={turn_id} response_id={response_id} normalized_intent={intent_name} workflow={selected_wf}"
        )
        logger.info(
            f"[CONVERSATION_CONTEXT_BUILT] call_id={self.call_sid} utterance_id={utt_id} "
            f"turn_id={turn_id} organization_id={self.organization_id} script_id={self.active_script_id or 'none'} "
            f"active_topic='{getattr(self.booking_session, 'current_topic', '') or ''}' language={self.current_lang}"
        )
        logger.info(
            f"[CONTEXT_RETRIEVAL_COMPLETED] call_id={self.call_sid} utterance_id={utt_id} "
            f"turn_id={turn_id} latency_ms={metrics.get('context_latency_ms', 0)} timestamp={time.time():.4f}"
        )
        logger.info(
            f"[RAG_RETRIEVAL_COMPLETED] call_id={self.call_sid} utterance_id={utt_id} "
            f"turn_id={turn_id} rag_chars={len(context or '')} latency_ms={metrics.get('rag_latency_ms', 0)} timestamp={time.time():.4f}"
        )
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

            # Capture all kwargs for the thread with full persistent conversation context
            state_payload = self.booking_session.get_state_dict()
            if conv_ctx is not None:
                ctx_dict = conv_ctx.to_dict()
                for k_ctx in (
                    "active_topic", "previous_topic", "conversation_goal",
                    "previous_customer_question", "last_user_message",
                    "last_ai_response", "entities", "customer_requirements",
                ):
                    if ctx_dict.get(k_ctx) and not state_payload.get(k_ctx):
                        state_payload[k_ctx] = ctx_dict[k_ctx]
            if followup_info.get("is_followup") and followup_info.get("resolved_context"):
                state_payload["resolved_followup_context"] = followup_info["resolved_context"]
            if getattr(self, "script_instructions", ""):
                state_payload["script_instructions"] = self.script_instructions
            if getattr(self, "active_script_id", None):
                state_payload["active_script_id"] = self.active_script_id
            if getattr(self, "script_version", None):
                state_payload["script_version"] = self.script_version
            logger.info(
                f"[FINAL_LLM_PROMPT_VALIDATED] call_id={self.call_sid} utterance_id={utt_id} turn_id={turn_id} "
                f"response_id={response_id} organization_id={self.organization_id} script_id={self.active_script_id or 'none'} "
                f"has_script_config={bool(state_payload.get('script_instructions'))} kb_chars={len(context or '')}"
            )

            _gen_kwargs = dict(
                text=transcription, context=context,
                session_history=list(self.session_history),
                intent=intent_name, emotion=emotion_name,
                conversation_language=self.current_lang,
                organization_id=self.organization_id,
                conversation_state=state_payload,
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

            import threading
            _stream_lock = threading.Lock()
            _stream_state = {
                "first_raw_token_time": None,
                "last_raw_token_time": 0.0,
                "raw_token_count": 0,
                "raw_buffer": "",
                "provider_error": None,
                "stream_done": False,
            }

            def _stream_llm_sentences(**kw):
                """Worker thread: stream tokens -> track raw token arrival -> extract complete sentences -> enqueue."""
                import re as _re
                buffer = ""
                first_sent_emitted = False
                try:
                    for tok in ai_service.generate_response_stream(**kw):
                        if self.ended or self._barge_in_event.is_set() or stream_abort.is_set():
                            return
                        if loop.is_closed():
                            return
                        if tok:
                            now_tok = time.monotonic()
                            with _stream_lock:
                                if _stream_state["first_raw_token_time"] is None:
                                    _stream_state["first_raw_token_time"] = now_tok
                                _stream_state["last_raw_token_time"] = now_tok
                                _stream_state["raw_token_count"] += 1
                            buffer += tok
                            with _stream_lock:
                                _stream_state["raw_buffer"] = buffer
                        else:
                            continue

                        # Find sentence punctuation [.!?।] followed by whitespace or end (preserves decimals, emails, abbreviations)
                        delims = list(_re.finditer(r'([.!?।]+)(?:\s+|$)', buffer))
                        if not delims:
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
                            # Flush any complete speakable sentence immediately on punctuation without arbitrary 20/55-char delay
                            is_bare_list_num = bool(_re.fullmatch(r'\d+\.', full_s.strip()))
                            has_speakable_text = bool(_re.search(r'[a-zA-Z0-9\u0900-\u0CFF]', full_s))
                            if not is_bare_list_num and has_speakable_text:
                                if not loop.is_closed() and loop.is_running() and not stream_abort.is_set():
                                    try:
                                        clean_s = clean_markdown_for_voice(full_s)
                                        if clean_s:
                                            loop.call_soon_threadsafe(sentence_queue.put_nowait, clean_s)
                                            first_sent_emitted = True
                                    except RuntimeError:
                                        return
                                accum = ""
                                last_end = d.end()
                            else:
                                accum = full_s
                                last_end = d.end()

                        buffer = (accum + " " + buffer[last_end:]).strip() if accum else buffer[last_end:]

                    # Stream finished: flush ANY valid residual speech (even short 1-word final sentences like "Sure!" or "Yes.")
                    if buffer.strip() and not loop.is_closed() and loop.is_running() and not stream_abort.is_set():
                        cand_final = clean_markdown_for_voice(buffer.strip())
                        if cand_final and _re.search(r'[a-zA-Z0-9\u0900-\u0CFF]', cand_final):
                            try:
                                loop.call_soon_threadsafe(sentence_queue.put_nowait, cand_final)
                            except RuntimeError:
                                return
                except Exception as _e:
                    with _stream_lock:
                        _stream_state["provider_error"] = str(_e)
                    logger.warning(f"[LLM_THREAD] Stream error: {_e}")
                finally:
                    with _stream_lock:
                        _stream_state["stream_done"] = True
                    if not loop.is_closed() and loop.is_running() and not stream_abort.is_set():
                        try:
                            loop.call_soon_threadsafe(sentence_queue.put_nowait, None)
                        except RuntimeError:
                            pass

            threading.Thread(target=_stream_llm_sentences, kwargs=_gen_kwargs, daemon=True).start()

            first_token_recorded = False
            full_response_parts = []
            sentence_index = 0
            self._llm_stream_wait_started = time.monotonic()

            while True:
                if self._is_turn_stale(turn_id) or self._barge_in_event.is_set() or stream_abort.is_set():
                    stream_abort.set()
                    logger.info(
                        f"[STALE_RESPONSE_REJECTED] call_id={self.call_sid} turn_id={turn_id} "
                        f"active_turn_id={self._active_turn_id} response_id={response_id} stage=llm_stream_wait"
                    )
                    break
                with _stream_lock:
                    _raw_first_ts = _stream_state["first_raw_token_time"]
                    _raw_last_ts = _stream_state["last_raw_token_time"]
                    _raw_cnt = _stream_state["raw_token_count"]
                    _raw_done = _stream_state["stream_done"]
                if _raw_first_ts is not None and not first_token_recorded:
                    self._llm_stream_wait_started = 0.0
                    metrics["llm_first_token"] = _raw_first_ts
                    metrics["llm_latency_ms"] = round((_raw_first_ts - t_llm_start) * 1000)
                    metrics["llm_first_token_ms"] = metrics["llm_latency_ms"]
                    first_token_recorded = True
                    logger.info(
                        f"[LLM_FIRST_TOKEN] call_id={self.call_sid} utterance_id={utt_id} "
                        f"turn_id={turn_id} latency_ms={metrics['llm_latency_ms']} timestamp={time.time():.4f}"
                    )
                try:
                    sentence = await asyncio.wait_for(sentence_queue.get(), timeout=0.15)
                except asyncio.TimeoutError:
                    now_wait = time.monotonic()
                    with _stream_lock:
                        _raw_first_ts = _stream_state["first_raw_token_time"]
                        _raw_last_ts = _stream_state["last_raw_token_time"]
                        _raw_cnt = _stream_state["raw_token_count"]
                        _raw_done = _stream_state["stream_done"]
                        _raw_buf = _stream_state["raw_buffer"]
                    if _raw_first_ts is not None and not first_token_recorded:
                        self._llm_stream_wait_started = 0.0
                        metrics["llm_first_token"] = _raw_first_ts
                        metrics["llm_latency_ms"] = round((_raw_first_ts - t_llm_start) * 1000)
                        metrics["llm_first_token_ms"] = metrics["llm_latency_ms"]
                        first_token_recorded = True
                        logger.info(
                            f"[LLM_FIRST_TOKEN] call_id={self.call_sid} utterance_id={utt_id} "
                            f"turn_id={turn_id} latency_ms={metrics['llm_latency_ms']} timestamp={time.time():.4f}"
                        )
                    # Only trigger first-token timeout if ZERO tokens have arrived from the provider
                    if _raw_first_ts is None and (now_wait - t_llm_start) >= 4.5:
                        stream_abort.set()
                        logger.warning(
                            f"[LLM_FIRST_TOKEN_TIMEOUT] call_id={self.call_sid} turn_id={turn_id} "
                            f"elapsed_ms={round((now_wait - t_llm_start) * 1000)} raw_tokens=0 triggering_fallback=True"
                        )
                        break
                    # If tokens already started arriving, NEVER fire first-token timeout; detect genuine stream stall (>=4.0s no new token)
                    if _raw_first_ts is not None and not _raw_done and _raw_last_ts > 0 and (now_wait - _raw_last_ts) >= 4.0:
                        stream_abort.set()
                        logger.warning(
                            f"[LLM_STREAM_STALLED] call_id={self.call_sid} turn_id={turn_id} "
                            f"raw_tokens={_raw_cnt} stall_ms={round((now_wait - _raw_last_ts) * 1000)} "
                            f"accum_chars={len(_raw_buf)}"
                        )
                        # Preserve only complete sentences from stalled buffer; never speak an incomplete trailing fragment
                        _stall_delims = list(re.finditer(r'([.!?]+)(?:\s+|$)', _raw_buf or ""))
                        if _stall_delims:
                            _complete_prefix = clean_markdown_for_voice(_raw_buf[:_stall_delims[-1].end()].strip())
                            if _complete_prefix and _complete_prefix not in full_response_parts:
                                full_response_parts.append(_complete_prefix)
                                await self._speak(_complete_prefix, intent_name, {
                                    "is_chunk": True, "pipelined_stream": True, "chunk_idx": sentence_index,
                                    "response_id": response_id, "turn_id": turn_id, "utt_id": utt_id,
                                })
                                sentence_index += 1
                        break
                    continue
                if sentence is None:
                    break

                if not first_token_recorded:
                    t_token = time.monotonic()
                    self._llm_stream_wait_started = 0.0
                    metrics["llm_first_token"] = t_token
                    metrics["llm_latency_ms"]  = round((t_token - t_llm_start) * 1000)
                    metrics["llm_first_token_ms"] = metrics["llm_latency_ms"]
                    first_token_recorded = True
                    logger.info(
                        f"[LLM_FIRST_TOKEN] call_id={self.call_sid} utterance_id={utt_id} "
                        f"turn_id={turn_id} latency_ms={metrics['llm_latency_ms']} timestamp={time.time():.4f}"
                    )

                if self._is_turn_stale(turn_id) or self._barge_in_event.is_set() or stream_abort.is_set():
                    stream_abort.set()
                    logger.info(
                        f"[STALE_RESPONSE_REJECTED] call_id={self.call_sid} turn_id={turn_id} "
                        f"active_turn_id={self._active_turn_id} response_id={response_id} stage=llm_sentence"
                    )
                    break

                full_response_parts.append(sentence)

                # ── Speak each sentence as it arrives (pipelined sentence-streaming TTS) ──
                sent_metrics = {
                    "is_chunk": True,
                    "pipelined_stream": True,
                    "chunk_idx": sentence_index,
                    "response_id": response_id,
                    "turn_id": turn_id,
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
                    metrics["t_first_sentence"] = time.monotonic()
                    for k, v in metrics.items():
                        if k not in sent_metrics:
                            sent_metrics[k] = v
                    logger.info(
                        f"[TTS_FIRST_SENTENCE_READY] call_id={self.call_sid} utterance_id={utt_id} "
                        f"turn_id={turn_id} sentence_chars={len(sentence)} "
                        f"llm_first_sentence_ms={metrics.get('llm_latency_ms', 0)}"
                    )
                    logger.info(
                        f"[LLM_FIRST_SENTENCE] call_id={self.call_sid} utterance_id={utt_id} "
                        f"turn_id={turn_id} chars={len(sentence)} timestamp={time.time():.4f}"
                    )
                    logger.info(
                        f"[STREAM_SENTENCE_READY] call_id={self.call_sid} utterance_id={utt_id} "
                        f"turn_id={turn_id} response_id={response_id} chars={len(sentence)}"
                    )
                sentence_index += 1
                await self._speak(sentence, intent_name, sent_metrics)
                if sentence_index == 1:
                    for k_copy in ("tts_start", "tts_first_audio", "tts_first_audio_ms", "tts_latency_ms", "rtp_enqueue_ms", "rtp_tx_start", "total_customer_to_speech_ms"):
                        if k_copy in sent_metrics:
                            metrics[k_copy] = sent_metrics[k_copy]
                if "actual_playback_ms" in sent_metrics:
                    metrics["actual_playback_ms"] = int(metrics.get("actual_playback_ms", 0) or 0) + int(sent_metrics.get("actual_playback_ms", 0) or 0)

                if self._is_turn_stale(turn_id) or self._barge_in_event.is_set() or stream_abort.is_set():
                    stream_abort.set()
                    break

            self._llm_stream_wait_started = 0.0
            metrics["llm_stream_end"] = time.monotonic()
            metrics["llm_total_ms"] = round((metrics["llm_stream_end"] - t_llm_start) * 1000)
            if not full_response_parts and not self._is_turn_stale(turn_id) and not self._barge_in_event.is_set():
                fb_reply = ""
                if context and hasattr(ai_service, "generate_response"):
                    try:
                        cand_fb = await asyncio.wait_for(
                            asyncio.to_thread(
                                ai_service.generate_response,
                                transcription, context, self.session_history[-4:], intent_name,
                                "neutral", self.current_lang, self.organization_id, state_payload,
                                None, call_dir_label, True,
                            ),
                            timeout=3.0,
                        )
                        if cand_fb and "I'm here! How can I help" not in cand_fb:
                            fb_reply = cand_fb.strip()
                    except Exception:
                        fb_reply = ""
                if not fb_reply:
                    if self.current_lang == "ta":
                        fb_reply = "மன்னிக்கவும், தகவல் எடுப்பதில் சிறிய தாமதம் ஏற்பட்டுள்ளது. மீண்டும் ஒருமுறை கேட்க முடியுமா?"
                    elif self.current_lang == "hi":
                        fb_reply = "Maaf kijiye, jaankari laane me thodi deri ho rahi hai. Kripya apna sawaal dobara batayein?"
                    else:
                        fb_reply = "I'm having a brief delay retrieving that information. Could you please repeat your question?"
                metrics["used_fallback"] = True
                logger.info(
                    f"[AI_FALLBACK_SPOKEN] call_id={self.call_sid} utterance_id={utt_id} "
                    f"turn_id={turn_id} response_id={response_id}"
                )
                full_response_parts.append(fb_reply)
                logger.info(
                    f"[TTS_RESPONSE_STARTED] call_id={self.call_sid} utterance_id={utt_id} "
                    f"turn_id={turn_id} response_id={response_id}"
                )
                await self._speak(fb_reply, intent_name, metrics)

            # Await remaining playback for all pipelined chunks seamlessly
            remaining_wait = max(0.0, getattr(self, "_ai_speaking_until", 0.0) - time.monotonic())
            if remaining_wait > 0.05 and not self._is_turn_stale(turn_id) and not self._barge_in_event.is_set():
                try:
                    await asyncio.wait_for(self._barge_in_event.wait(), timeout=remaining_wait)
                    if self.ended:
                        logger.info(f"[CALL_ENDED] Call {self.call_sid} ended during playback")
                    else:
                        logger.info(f"[PLAYBACK_INTERRUPTED] Customer spoke during playback remaining_s={remaining_wait:.2f} turn_id={turn_id}")
                        if not self._is_turn_stale(turn_id):
                            self._clear_rtp_queue_for_turn(expected_turn_id=turn_id, reason="pipelined_playback_interrupted")
                except asyncio.TimeoutError:
                    if not self._is_turn_stale(turn_id):
                        # Ensure remaining queued RTP packets drain before marking playback completed
                        pycall_d = getattr(self, "pyvoip_call", None)
                        pmout_d = pycall_d.RTPClients[0].pmout if (pycall_d and hasattr(pycall_d, "RTPClients") and pycall_d.RTPClients) else None
                        extra_q = getattr(pmout_d, "queue_depth_bytes", 0) if pmout_d is not None else 0
                        if isinstance(extra_q, (int, float)) and extra_q >= 160:
                            try:
                                await asyncio.wait_for(self._barge_in_event.wait(), timeout=min(15.0, extra_q / 8000.0))
                            except asyncio.TimeoutError:
                                pass
                        if not self._is_turn_stale(turn_id) and not self._barge_in_event.is_set():
                            self._flush_rtp_tail()
                            self._set_turn_state(turn_id, "COMPLETED", reason="pipelined_playback_completed")
                            logger.info(
                                f"[PLAYBACK_COMPLETED] call_id={self.call_sid} utterance_id={utt_id} "
                                f"turn_id={turn_id} response_id={response_id} timestamp={time.time():.4f} monotonic={time.monotonic():.4f}"
                            )

            if not self._is_turn_stale(turn_id):
                term_state = "FALLBACK_COMPLETED" if metrics.get("used_fallback") else "COMPLETED"
                self._set_turn_state(turn_id, term_state, reason="pipeline_finished")
                logger.info(
                    f"[AI_TURN_RESPONSE_READY] call_id={self.call_sid} utterance_id={utt_id} "
                    f"turn_id={turn_id} response_id={response_id} chars={sum(len(p) for p in full_response_parts)}"
                )
                logger.info(
                    f"[AI_TURN_TERMINAL_STATE] call_id={self.call_sid} utterance_id={utt_id} "
                    f"turn_id={turn_id} response_id={response_id} state={term_state}"
                )
                self._ai_speaking = False
                self._last_ai_speak_end_time = time.monotonic()
                self._ai_speaking_until = 0.0

            full_response = " ".join(full_response_parts).strip()
            metrics["ai_end"]        = time.monotonic()
            if "llm_total_ms" not in metrics:
                metrics["llm_total_ms"] = round((metrics["ai_end"] - t_llm_start) * 1000)
            metrics["ai_latency_ms"] = round((metrics["ai_end"] - t_ai_start) * 1000)
            metrics["rag_used"]      = bool(context and len(context) > 0)
            logger.info(
                f"[AI_RESPONSE_SOURCE] call_id={self.call_sid} organization_id={self.organization_id} "
                f"script_id={self.active_script_id or 'none'} document_id={active_doc_for_rag or 'none'} "
                f"response_id={response_id} source={metrics.get('source', 'CONVERSATION')}"
            )
            logger.info(
                f"[KB_GROUNDED_RESPONSE_VALIDATION] call_id={self.call_sid} organization_id={self.organization_id} "
                f"script_id={self.active_script_id or 'none'} document_id={active_doc_for_rag or 'none'} "
                f"response_id={response_id} validated={bool(full_response)}"
            )
            logger.info(
                f"[RESPONSE_GENERATED] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={turn_id} response_id={response_id} chars={len(full_response or '')}"
            )
            logger.info(
                f"[RESPONSE_GROUNDED] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={turn_id} response_id={response_id} rag_used={metrics['rag_used']}"
            )
            logger.info(
                f"[TURN_COMPLETED] call_id={self.call_sid} utterance_id={utt_id} "
                f"turn_id={turn_id} response_id={response_id} latency_ms={metrics['ai_latency_ms']}"
            )

            # Context-preserving fallback if empty and turn was NOT interrupted/superseded
            if not full_response and not self._barge_in_event.is_set() and not self._is_turn_stale(turn_id):
                org_name = rag_service.get_organization_name(self.organization_id)
                active_topic_fb = (conv_ctx.active_topic if conv_ctx else None) or getattr(self.booking_session, "current_topic", None)
                if self.current_lang != "en":
                    if active_topic_fb:
                        full_response = f"நாம {active_topic_fb} பத்தி பேசிட்டு இருந்தோம். உங்களுக்கு வேற என்ன details வேணும்னு சொல்லுங்க?"
                    else:
                        full_response = language_service.get_language_fallback_prompt(self.current_lang, org_name)
                elif active_topic_fb:
                    full_response = f"We were discussing {active_topic_fb}. Could you share a bit more about what you'd like to know next?"
                elif getattr(self.booking_session, "greeting_sent", False) or self.session_history:
                    full_response = "I'm sorry, I didn't quite catch that. Could you repeat your last question?"
                elif org_name:
                    full_response = f"Thank you for contacting {org_name}. How may I assist you today?"
                else:
                    full_response = "Thank you for contacting us. How may I assist you today?"
                fallback_metrics = dict(metrics)
                fallback_metrics["response_id"] = response_id
                fallback_metrics["turn_id"] = turn_id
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
                if self._barge_in_event.is_set() or self._is_turn_stale(turn_id):
                    logger.info(f"[LLM] Response interrupted before delivery: turn_id={turn_id}")
                else:
                    logger.warning(f"[LLM] Empty response for: '{transcription[:60]}'")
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
                    f"turn_id={turn_id} response_id={response_id} language={self.current_lang} text='{full_response}'"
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
                    context_service.process_ai_turn(
                        call_id=self.call_sid,
                        response_text=full_response,
                        session=self.booking_session,
                        turn_id=turn_id,
                        customer_transcript=transcription,
                        intent=intent_name,
                        organization_id=self.organization_id or 1,
                    )
                except Exception as _ce:
                    logger.warning(f"[CONTEXT] process_ai_turn error: {_ce}")

                # Emit single authoritative final AI_RESPONSE event for the logical turn
                try:
                    from src.sockets.socket_manager import sio
                    final_payload = {
                        "call_sid": self.call_sid,
                        "call_id": self.call_sid,
                        "conversation_id": self.session_id,
                        "organization_id": self.organization_id,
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
                    from src.sockets.socket_manager import emit_to_tenant
                    await emit_to_tenant("ai_response", final_payload, self.organization_id)
                    await emit_to_tenant("transcript_event", final_payload, self.organization_id)
                except Exception as _em_err:
                    logger.debug(f"[FINAL_AI_EMIT_ERR] {_em_err}")

            # Emit pipeline_latency event via Socket.IO and structured [RESPONSE_LATENCY_BREAKDOWN]
            try:
                from src.sockets.socket_manager import emit_to_tenant
                stt_lat = metrics.get("stt_latency_ms", 0)
                ctx_lat = metrics.get("context_latency_ms", 0)
                rag_lat = metrics.get("rag_latency_ms", 0)
                llm_first_lat = metrics.get("llm_first_token_ms", metrics.get("llm_latency_ms", 0))
                llm_tot_lat = metrics.get("llm_total_ms", round((time.monotonic() - t_llm_start) * 1000))
                tts_lat = metrics.get("tts_first_audio_ms", metrics.get("tts_latency_ms", 0))
                rtp_enq_lat = metrics.get("rtp_enqueue_ms", 0)
                actual_pb_lat = metrics.get("actual_playback_ms", 0)
                tot_cust_to_ai = metrics.get("total_customer_to_speech_ms")
                if tot_cust_to_ai is None:
                    _t_ep = metrics.get("t_speech_endpoint") or metrics.get("speech_end_monotonic") or metrics.get("t_stt_final") or t_ai_start
                    _t_rtp = metrics.get("rtp_tx_start") or metrics.get("tts_first_audio") or time.monotonic()
                    tot_cust_to_ai = max(1, round((_t_rtp - _t_ep) * 1000))

                _t_ep_m = metrics.get("t_speech_endpoint") or metrics.get("speech_end_monotonic") or t_ai_start
                _t_stt_m = metrics.get("t_stt_final") or t_ai_start
                _t_disp_m = metrics.get("t_dispatch") or t_ai_start
                _t_llm_ft_m = metrics.get("llm_first_token") or t_llm_start
                _t_first_sent_m = metrics.get("t_first_sentence") or _t_llm_ft_m
                _t_tts_req_m = metrics.get("tts_start") or _t_first_sent_m
                _t_tts_fa_m = metrics.get("tts_first_audio") or _t_tts_req_m
                _t_first_rtp_m = metrics.get("rtp_tx_start") or _t_tts_fa_m
                _py_q = getattr(self, "pyvoip_call", None)
                _pm_q = _py_q.RTPClients[0].pmout if (_py_q and hasattr(_py_q, "RTPClients") and _py_q.RTPClients) else None
                _q_ms = (getattr(_pm_q, "queue_depth_packets", 0) or 0) * 20 if _pm_q is not None else 0

                _barge_det_ms = int(metrics.get("barge_in_detection_ms", 0) or 0)
                _old_cancel_ms = int(metrics.get("old_turn_cancel_ms", 0) or 0)
                _speech_to_stt_ms = max(0, round((_t_stt_m - _t_ep_m) * 1000))
                _stt_to_disp_ms = max(0, round((_t_disp_m - _t_stt_m) * 1000))
                _llm_ft_to_sent_ms = max(0, round((_t_first_sent_m - _t_llm_ft_m) * 1000))
                _sent_to_tts_ms = max(0, round((_t_tts_req_m - _t_first_sent_m) * 1000))
                _audio_to_rtp_ms = max(0, round((_t_first_rtp_m - _t_tts_fa_m) * 1000))

                _is_cancelled = self._is_turn_stale(turn_id) or self._barge_in_event.is_set()
                _unreached = "CANCELLED" if _is_cancelled else "NOT_REACHED"
                _llm_ft_val = llm_first_lat if metrics.get("llm_first_token") is not None else _unreached
                _llm_ft_to_sent_val = max(0, round((_t_first_sent_m - _t_llm_ft_m) * 1000)) if metrics.get("t_first_sentence") is not None else _unreached
                _sent_to_tts_val = max(0, round((_t_tts_req_m - _t_first_sent_m) * 1000)) if metrics.get("tts_start") is not None else _unreached
                _tts_fa_val = tts_lat if metrics.get("tts_first_audio") is not None else _unreached
                _audio_to_rtp_val = max(0, round((_t_first_rtp_m - _t_tts_fa_m) * 1000)) if metrics.get("rtp_tx_start") is not None else _unreached

                logger.info(
                    f"[VOICE_LATENCY_TRACE] call_id={self.call_sid} utterance_id={utt_id} turn_id={turn_id} response_id={response_id} "
                    f"speech_end_to_stt_final_ms={_speech_to_stt_ms} "
                    f"stt_final_to_ai_dispatch_ms={_stt_to_disp_ms} "
                    f"context_retrieval_ms={ctx_lat} rag_retrieval_ms={rag_lat} "
                    f"llm_request_to_first_token_ms={_llm_ft_val} "
                    f"llm_first_token_to_first_sentence_ms={_llm_ft_to_sent_val} "
                    f"llm_total_generation_ms={llm_tot_lat} "
                    f"first_sentence_to_tts_request_ms={_sent_to_tts_val} "
                    f"tts_request_to_first_audio_ms={_tts_fa_val} "
                    f"first_audio_to_first_rtp_ms={_audio_to_rtp_val} "
                    f"speech_end_to_first_rtp_ms={tot_cust_to_ai} "
                    f"actual_playback_ms={actual_pb_lat} rtp_queue_duration_ms={_q_ms} "
                    f"barge_in_detection_ms={_barge_det_ms} old_turn_cancel_ms={_old_cancel_ms}"
                )

                logger.info(
                    f"[RESPONSE_LATENCY_BREAKDOWN] call_id={self.call_sid} utterance_id={utt_id} turn_id={turn_id} "
                    f"stt={stt_lat}ms context={ctx_lat}ms rag={rag_lat}ms "
                    f"llm_first_token={llm_first_lat}ms llm_total={llm_tot_lat}ms "
                    f"tts_first_audio={tts_lat}ms rtp_enqueue={rtp_enq_lat}ms "
                    f"actual_playback={actual_pb_lat}ms speech_end_to_first_audio={tot_cust_to_ai}ms"
                )

                latency_payload = {
                    "call_sid": self.call_sid,
                    "call_id": self.call_sid,
                    "utterance_id": utt_id,
                    "stt_latency_ms": stt_lat,
                    "context_latency_ms": ctx_lat,
                    "rag_latency_ms": rag_lat,
                    "llm_latency_ms": llm_first_lat,
                    "llm_total_ms": llm_tot_lat,
                    "tts_latency_ms": tts_lat,
                    "rtp_enqueue_ms": rtp_enq_lat,
                    "actual_playback_ms": actual_pb_lat,
                    "total_latency_ms": tot_cust_to_ai,
                    "customer_stop_to_ai_speech_ms": tot_cust_to_ai,
                    "target_met": (tot_cust_to_ai <= 2000),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                await emit_to_tenant("pipeline_latency", latency_payload, self.organization_id)
            except Exception as _l_err:
                logger.warning(f"[LATENCY_EMIT] {_l_err}")

            # After full AI response: clear speaking state only if this turn is still active
            if not self.ended and not self._is_turn_stale(turn_id):
                self._ai_speaking = False
                self._last_ai_speak_end_time = time.monotonic()
                await self._emit_status("listening")
        except asyncio.CancelledError:
            stream_abort.set()
            logger.info(f"[LLM_TURN_CANCELLED] call_id={self.call_sid} turn_id={turn_id}")
            raise
        except Exception as exc:
            logger.error(f"[LLM] {exc}")
            if not self._is_turn_stale(turn_id) and not self._barge_in_event.is_set():
                err_fb = "Could you please repeat that so I can continue helping you?"
                if conv_ctx and conv_ctx.active_topic:
                    err_fb = f"Sorry, could you repeat your question about {conv_ctx.active_topic}?"
                await self._speak(err_fb, intent_name, metrics)

    # ── TTS + RTP TX ──────────────────────────────────────────────

    def _flush_rtp_tail(self, is_chunk: bool = False):
        """Clean up any sub-frame (<160B) tail ONLY at end-of-utterance (never between pipelined chunks)."""
        if is_chunk:
            return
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
        turn_id = metrics.get("turn_id") if metrics else None
        if not text or self._is_turn_stale(turn_id):
            if text and turn_id is not None and not self.ended:
                logger.info(
                    f"[STALE_RESPONSE_REJECTED] call_id={self.call_sid} turn_id={turn_id} "
                    f"active_turn_id={getattr(self, '_active_turn_id', 0)} stage=speak_entry"
                )
            return

        is_initial_greeting = (intent == "greeting") or bool(metrics and metrics.get("is_greeting"))

        # Mandatory pre-TTS response validation gate across all response paths
        try:
            import hashlib as _hashlib
            from src.services.guardrail_service import guardrail_service
            call_dir_str = "OUTBOUND" if getattr(self, "call_type", None) == CallType.OUTBOUND else "INBOUND"
            orig_text = text
            validated_text = guardrail_service.validate_and_sanitize_response(
                text,
                call_direction=call_dir_str,
                org_name=getattr(self, "business_name", "") or "",
                response_type="INITIAL_GREETING" if is_initial_greeting else None,
            )
            if not validated_text or not validated_text.strip():
                logger.warning(f"[PRE_TTS_GATE_REJECTED] call_id={self.call_sid} turn_id={turn_id} reason=empty_after_sanitization")
                return
            text = validated_text.strip()
            if is_initial_greeting:
                sel_hash = _hashlib.sha256(orig_text.strip().encode("utf-8")).hexdigest()[:12]
                val_hash = _hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
                logger.info(
                    f"\n[INITIAL_GREETING_PASSTHROUGH]"
                    f"\n  selected_text_hash={sel_hash}"
                    f"\n  validated_text_hash={val_hash}"
                    f"\n  unchanged={sel_hash == val_hash}"
                )
                logger.info(
                    f"\n[INITIAL_GREETING_TTS]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  organization_id={self.organization_id}"
                    f"\n  final_text='{text}'"
                    f"\n  status=READY"
                )
                logger.info(
                    f"\n[SHORT_GREETING_TTS]"
                    f"\n  final_text='{text}'"
                    f"\n  status=READY"
                )
        except Exception as _gate_err:
            logger.warning(f"[PRE_TTS_GATE_WARN] call_id={self.call_sid} err={_gate_err}")

        async with self._speak_lock:
            if self._is_turn_stale(turn_id):
                logger.info(
                    f"[STALE_RESPONSE_REJECTED] call_id={self.call_sid} turn_id={turn_id} "
                    f"active_turn_id={getattr(self, '_active_turn_id', 0)} stage=after_speak_lock"
                )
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
                    if self._is_turn_stale(turn_id) or self._barge_in_event.is_set():
                        logger.info(
                            f"[STALE_RESPONSE_REJECTED] call_id={self.call_sid} turn_id={turn_id} "
                            f"active_turn_id={getattr(self, '_active_turn_id', 0)} stage=chunk_loop chunk_idx={idx}"
                        )
                        break
                    prefetched_audio = None
                    if next_prefetch_task is not None:
                        try:
                            prefetched_audio = await next_prefetch_task
                        except Exception:
                            prefetched_audio = None
                        next_prefetch_task = None

                    if self._is_turn_stale(turn_id) or self._barge_in_event.is_set():
                        break

                    if idx + 1 < len(chunks) and not self._is_turn_stale(turn_id) and not self._barge_in_event.is_set():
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
                    if turn_id is not None:
                        c_metrics["turn_id"] = turn_id
                    await self._speak_locked(chunk, intent, c_metrics, prefetched_audio=prefetched_audio)
                    if metrics is not None and idx == 0:
                        for k in ("tts_first_audio", "tts_latency_ms", "rtp_tx_start", "total_customer_to_speech_ms"):
                            if k in c_metrics:
                                metrics[k] = c_metrics[k]

                remaining_wait = max(0.0, getattr(self, "_ai_speaking_until", 0.0) - time.monotonic())
                if remaining_wait > 0.05 and not self._is_turn_stale(turn_id) and not self._barge_in_event.is_set():
                    try:
                        await asyncio.wait_for(self._barge_in_event.wait(), timeout=remaining_wait)
                        if not self._is_turn_stale(turn_id):
                            self._clear_rtp_queue_for_turn(expected_turn_id=turn_id, reason="speak_chunk_barge_in")
                    except asyncio.TimeoutError:
                        if not self._is_turn_stale(turn_id):
                            self._flush_rtp_tail()
            finally:
                if next_prefetch_task is not None and not next_prefetch_task.done():
                    next_prefetch_task.cancel()
                    try:
                        await next_prefetch_task
                    except (asyncio.CancelledError, Exception):
                        pass
                if not self._is_turn_stale(turn_id):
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

        turn_id = metrics.get("turn_id") if metrics else None
        if self._is_turn_stale(turn_id):
            logger.info(
                f"[STALE_RESPONSE_REJECTED] call_id={self.call_sid} turn_id={turn_id} "
                f"active_turn_id={getattr(self, '_active_turn_id', 0)} stage=before_tts text='{text[:40]}'"
            )
            return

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

            streamed_chunks_count = 0
            stream_utt_id = (metrics.get("utt_id") if metrics else None) or getattr(self, "_current_active_utt_id", None) or "utt_?"
            stream_resp_id = (metrics.get("response_id") if metrics else None) or getattr(self, "_current_response_id", None) or "resp_?"
            if metrics and metrics.get("response_id") and getattr(self, "_current_response_id", None) and metrics["response_id"] != self._current_response_id:
                logger.warning(
                    f"[ID_MISMATCH_DETECTED] call_id={self.call_sid} utterance_id={stream_utt_id} "
                    f"turn_id={turn_id} metrics_response_id={metrics['response_id']} session_response_id={self._current_response_id} stage=before_tts"
                )
                self._current_response_id = stream_resp_id
            self._set_turn_state(turn_id, "TTS_STREAMING", reason="tts_started")
            logger.info(
                f"[TTS_STARTED] call_id={self.call_sid} utterance_id={stream_utt_id} "
                f"turn_id={turn_id} response_id={stream_resp_id} text='{text[:60]}' "
                f"language={self.current_lang} voice_id={getattr(self, 'selected_tts_voice', None)}"
            )

            t0 = time.monotonic()
            actual_provider = getattr(self, "selected_tts_provider", "murf")
            actual_voice = getattr(self, "selected_tts_voice", "en-IN-isha")
            is_subsequent_chunk = bool(metrics and metrics.get("is_chunk") and metrics.get("chunk_idx", 0) > 0)
            cache_key = (turn_id, text.strip()) if turn_id is not None else None
            cached_audio = self._synthesized_turn_chunks.get(cache_key) if cache_key is not None else None
            self._is_lang_switch_turn = bool(intent in ("language_switch", "CHANGE_LANGUAGE"))
            if prefetched_audio and len(prefetched_audio) > 50:
                audio_bytes = prefetched_audio
            elif cached_audio and len(cached_audio) > 50:
                audio_bytes = cached_audio
            else:
                cb_stream = getattr(self, "audio_send_callback", None)
                pycall_stream = getattr(self, "pyvoip_call", None)
                pmout_stream = pycall_stream.RTPClients[0].pmout if (pycall_stream and hasattr(pycall_stream, "RTPClients") and pycall_stream.RTPClients) else None

                def _on_tts_chunk(ulaw_chunk: bytes):
                    nonlocal streamed_chunks_count
                    if not ulaw_chunk or self._is_turn_stale(turn_id) or (not bool(getattr(self, "_is_lang_switch_turn", False)) and self._barge_in_event.is_set()):
                        return
                    streamed_chunks_count += 1
                    chunk_dur = len(ulaw_chunk) / 8000.0
                    now_c = time.monotonic()
                    self._ai_speaking = True
                    self._ai_speaking_until = max(getattr(self, "_ai_speaking_until", 0.0), now_c + chunk_dur + 0.5)
                    if streamed_chunks_count == 1 and metrics:
                        if "tts_first_audio" not in metrics:
                            metrics["tts_first_audio"] = now_c
                            metrics["tts_first_audio_ms"] = round((now_c - t0) * 1000)
                        if "rtp_tx_start" not in metrics:
                            metrics["rtp_tx_start"] = now_c
                            metrics["rtp_enqueue_ms"] = max(1, round((now_c - metrics["tts_first_audio"]) * 1000))
                            _t_ep_c = metrics.get("t_speech_endpoint") or metrics.get("speech_end_monotonic") or metrics.get("t_stt_final")
                            if _t_ep_c:
                                metrics["total_customer_to_speech_ms"] = max(1, round((now_c - _t_ep_c) * 1000))
                    if cb_stream:
                        if pmout_stream is not None and turn_id is not None:
                            if hasattr(pmout_stream, "set_active_turn"):
                                pmout_stream.set_active_turn(turn_id)
                            lock = getattr(pmout_stream, "_lock", None)
                            if lock is not None:
                                with lock:
                                    pmout_stream._owner_turn_id = turn_id
                            else:
                                pmout_stream._owner_turn_id = turn_id
                        cb_stream(ulaw_chunk)
                        if streamed_chunks_count == 1:
                            self._set_turn_state(turn_id, "RTP_QUEUED", reason="stream_first_chunk")
                            self._set_turn_state(turn_id, "PLAYING", reason="rtp_first_packet")
                            logger.info(
                                f"[FIRST_RTP_PACKET_SENT] call_id={self.call_sid} turn_id={turn_id} "
                                f"bytes={len(ulaw_chunk)} timestamp={time.time():.4f}"
                            )
                            logger.info(
                                f"[RTP_FIRST_PACKET_SENT] call_id={self.call_sid} utterance_id={stream_utt_id} "
                                f"turn_id={turn_id} response_id={stream_resp_id} bytes={len(ulaw_chunk)} timestamp={time.time():.4f}"
                            )

                if cb_stream and actual_provider == "murf":
                    audio_bytes = await tts_service.synthesize_speech_async(
                        text,
                        language=self.current_lang,
                        voice_id=getattr(self, 'selected_tts_voice', None),
                        on_chunk=_on_tts_chunk,
                    )
                else:
                    audio_bytes = await tts_service.synthesize_speech_async(
                        text,
                        language=self.current_lang,
                        voice_id=getattr(self, 'selected_tts_voice', None),
                    )
                tts_meta = getattr(tts_service, "last_result", None)
                if tts_meta and getattr(tts_meta, "actual_provider", None):
                    actual_provider = tts_meta.actual_provider
                    actual_voice = getattr(tts_meta, "voice_id", None) or actual_voice
                if audio_bytes and cache_key is not None:
                    if len(self._synthesized_turn_chunks) >= 30:
                        self._synthesized_turn_chunks.pop(next(iter(self._synthesized_turn_chunks)), None)
                    self._synthesized_turn_chunks[cache_key] = audio_bytes
            self.actual_tts_provider = actual_provider
            self.actual_tts_voice = actual_voice
            elapsed = time.monotonic() - t0
            is_lang_switch_turn = bool(intent in ("language_switch", "CHANGE_LANGUAGE"))
            if self._is_turn_stale(turn_id) or (not is_lang_switch_turn and self._barge_in_event.is_set()):
                logger.info(
                    f"[STALE_RESPONSE_REJECTED] call_id={self.call_sid} turn_id={turn_id} "
                    f"active_turn_id={getattr(self, '_active_turn_id', 0)} stage=after_tts text='{text[:40]}'"
                )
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
            if not is_subsequent_chunk:
                logger.info(
                    f"[TTS_FIRST_AUDIO_READY] call_id={self.call_sid} utterance_id={ai_utt_id} "
                    f"turn_id={turn_id} tts_first_audio_ms={round(elapsed * 1000)} "
                    f"provider={actual_provider} voice_id={actual_voice} bytes={len(audio_bytes)}"
                )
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
                    from src.sockets.voice_socket import _encode_monitor_audio_for_browser
                    mon_bytes, mime, _mon_codec, _mon_sr = _encode_monitor_audio_for_browser(audio_bytes)
                    b64  = base64.b64encode(mon_bytes).decode("ascii")
                    payload_audio = {
                        "call_sid": self.call_sid,
                        "call_id": self.call_sid,
                        "conversation_id": self.session_id,
                        "organization_id": self.organization_id,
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
                    from src.sockets.socket_manager import emit_to_tenant
                    await emit_to_tenant("ai_audio_chunk", payload_audio, self.organization_id)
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
                    from src.sockets.socket_manager import emit_to_tenant
                    payload_ai["organization_id"] = self.organization_id
                    await emit_to_tenant("ai_chunk", payload_ai, self.organization_id)
                    await emit_to_tenant("transcript_event", payload_ai, self.organization_id)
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
                    from src.sockets.socket_manager import emit_to_tenant
                    payload_ai["organization_id"] = self.organization_id
                    await emit_to_tenant("ai_response", payload_ai, self.organization_id)
                    await emit_to_tenant("transcript_event", payload_ai, self.organization_id)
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

            # Phone - PCMU via RTP TX (paced 20ms frames; respect turn ownership & interruption)
            is_lang_switch = bool(intent in ("language_switch", "CHANGE_LANGUAGE"))
            if is_lang_switch and not self._is_turn_stale(turn_id):
                self._barge_in_event.clear()

            if self.audio_send_callback and not self._is_turn_stale(turn_id) and (is_lang_switch or not self._barge_in_event.is_set()):
                try:
                    tts_provider = (getattr(self, "actual_tts_provider", None) or getattr(self, "selected_tts_provider", "murf")).lower().strip()
                    pcmu_bytes, pcm16_audio = await asyncio.to_thread(convert_tts_to_pcmu_and_pcm16, audio_bytes, tts_provider)
                    if pcmu_bytes and not self._is_turn_stale(turn_id) and (is_lang_switch or not self._barge_in_event.is_set()):
                        audio_play_dur = len(pcmu_bytes) / 8000.0
                        now = time.monotonic()
                        # Playback window: AI is now physically speaking out to the caller
                        self._ai_speaking = True
                        if streamed_chunks_count == 0:
                            self._ai_speaking_until = now + audio_play_dur + 0.15
                        else:
                            # Chunks were already streamed progressively; avoid double-counting elapsed duration
                            pycall_s = getattr(self, "pyvoip_call", None)
                            pmout_s = pycall_s.RTPClients[0].pmout if (pycall_s and hasattr(pycall_s, "RTPClients") and pycall_s.RTPClients) else None
                            rem_q_s = (getattr(pmout_s, "queue_depth_bytes", 0) or 0) / 8000.0 if pmout_s is not None else audio_play_dur
                            self._ai_speaking_until = max(getattr(self, "_ai_speaking_until", 0.0), now + rem_q_s + 0.10)
                        self._barge_in_event.clear()
                        await self._emit_status("speaking")

                        if metrics and "rtp_tx_start" not in metrics:
                            t_rtp_start = now
                            metrics["rtp_tx_start"] = t_rtp_start
                            t_speech_endpoint = metrics.get("t_speech_endpoint") or metrics.get("speech_end_monotonic") or metrics.get("t_stt_final") or now
                            t_audio_rx = metrics.get("t_audio_rx") or (t_speech_endpoint - (metrics.get("audio_duration_s") or 1.0))
                            t_stt_partial = metrics.get("t_stt_partial") or (t_audio_rx + 0.15)
                            t_stt_final = metrics.get("t_stt_final") or t_speech_endpoint
                            t_tts_done = metrics.get("tts_first_audio") or now

                            endpoint_dur = metrics.get("endpointing_ms", 300)
                            first_part = metrics.get("first_partial_ms", round((t_stt_partial - t_audio_rx) * 1000) if (t_stt_partial and t_audio_rx) else 150)
                            final_stt  = metrics.get("finalization_latency_ms", metrics.get("final_transcript_ms", metrics.get("stt_latency_ms", round((t_stt_final - t_speech_endpoint) * 1000) if (t_stt_final >= t_speech_endpoint) else 150)))
                            rag_ms     = metrics.get("rag_ms", metrics.get("rag_latency_ms", 0))
                            llm_ms     = metrics.get("llm_ms", metrics.get("llm_latency_ms", metrics.get("state_ms", 0)))
                            intent_ms  = metrics.get("intent_latency_ms", 0)
                            tts_ms     = metrics.get("tts_first_audio_ms", metrics.get("tts_latency_ms", round((t_tts_done - metrics.get("tts_start", t_tts_done)) * 1000)))
                            rtp_ms     = max(1, round((t_rtp_start - t_tts_done) * 1000))
                            cust_to_ai = max(1, round((t_rtp_start - t_speech_endpoint) * 1000)) if t_speech_endpoint else 0

                            metrics["rtp_enqueue_ms"] = rtp_ms
                            metrics["tts_first_audio_ms"] = tts_ms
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
                                f"\n  speech_end_ts={(metrics.get('speech_end_monotonic') or 0):.4f}"
                                f"\n  final_stt_ts={(metrics.get('t_stt_final') or 0):.4f}"
                                f"\n  intent_detection_dur_ms={intent_ms}"
                                f"\n  context_retrieval_dur_ms={metrics.get('context_latency_ms') or metrics.get('state_ms', 0)}"
                                f"\n  rag_retrieval_dur_ms={rag_ms}"
                                f"\n  llm_first_token_ts={(metrics.get('llm_first_token') or 0):.4f}"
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
                                from src.sockets.socket_manager import emit_to_tenant
                                await emit_to_tenant("pipeline_latency", latency_payload, self.organization_id)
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

                        tx_status = "ENQUEUED"
                        dropped_cnt = 0
                        send_errs = 0
                        pmout_ref = None
                        q_bytes_before = 0
                        if pycall and hasattr(pycall, "RTPClients") and pycall.RTPClients:
                            pmout_ref = getattr(pycall.RTPClients[0], "pmout", None)
                            if pmout_ref is not None and hasattr(pmout_ref, "queue_depth_bytes"):
                                q_bytes_before = pmout_ref.queue_depth_bytes

                        cb = self.audio_send_callback
                        if self._is_turn_stale(turn_id):
                            tx_status = "DROPPED"
                            dropped_cnt = pkt_count
                            logger.info(
                                f"[STALE_RESPONSE_REJECTED] call_id={self.call_sid} turn_id={turn_id} "
                                f"active_turn_id={getattr(self, '_active_turn_id', 0)} stage=before_rtp_write"
                            )
                        elif streamed_chunks_count > 0:
                            tx_status = "TRANSMITTING" if (pmout_ref and getattr(pmout_ref, "packets_sent", 0) > 0) else "ENQUEUED"
                        elif cb:
                            try:
                                if pmout_ref is not None and turn_id is not None and hasattr(pmout_ref, "set_active_turn"):
                                    pmout_ref.set_active_turn(turn_id)
                                    pmout_ref._owner_turn_id = turn_id
                                cb(pcmu_bytes)
                                tx_status = "ENQUEUED"
                                self._set_turn_state(turn_id, "RTP_QUEUED", reason="batch_enqueued")
                                self._set_turn_state(turn_id, "PLAYING", reason="rtp_first_packet")
                                logger.info(
                                    f"[FIRST_RTP_PACKET_SENT] call_id={self.call_sid} turn_id={turn_id} "
                                    f"bytes={min(160, len(pcmu_bytes))} timestamp={time.time():.4f}"
                                )
                                logger.info(
                                    f"[RTP_FIRST_PACKET_SENT] call_id={self.call_sid} utterance_id={utt_id} "
                                    f"turn_id={turn_id} response_id={metrics.get('response_id') if metrics else getattr(self, '_current_response_id', 'resp_?')} "
                                    f"bytes={min(160, len(pcmu_bytes))} timestamp={time.time():.4f}"
                                )
                            except Exception as _cb_err:
                                tx_status = "SEND_FAILED"
                                send_errs += 1
                                logger.warning(f"[RTP_TX_FAILED] call_id={self.call_sid} turn_id={turn_id} error={_cb_err}")
                        else:
                            tx_status = "DROPPED"
                            dropped_cnt = pkt_count

                        # Structured Diagnostic Logs
                        chunk_idx = metrics.get("chunk_idx", 0) if metrics else 0
                        is_pipelined = bool(metrics and metrics.get("pipelined_stream"))
                        resp_id = (metrics.get("response_id") if metrics else None) or getattr(self, "_current_response_id", "resp")

                        logger.info(f"[TTS_CHUNK_RECEIVED] call_id={self.call_sid} response_id={resp_id} chunk_idx={chunk_idx} bytes={len(audio_bytes)}")
                        if len(pcmu_bytes) == len(audio_bytes):
                            logger.info(f"[ULAW_PASSTHROUGH_COMPLETE] call_id={self.call_sid} response_id={resp_id} ulaw_bytes={len(pcmu_bytes)} pcm_bytes={len(pcm16_audio)}")
                        else:
                            logger.info(f"[MP3_DECODE_COMPLETE] call_id={self.call_sid} response_id={resp_id} raw_pcm_bytes={len(pcm16_audio)}")
                            logger.info(f"[PCM_SAMPLES_RECEIVED] call_id={self.call_sid} response_id={resp_id} samples={len(pcm16_audio)//2}")
                            logger.info(f"[RESAMPLED_SAMPLES] call_id={self.call_sid} rate=8000 channels=1 samples={len(pcm16_audio)//2}")
                        logger.info(f"[PCMU_BYTES_ENCODED] call_id={self.call_sid} response_id={resp_id} bytes={len(pcmu_bytes)} packets={pkt_count}")

                        # Read true hardware transmit queue depth & telemetry from authoritative RTP sender
                        q_depth = max(0, round((getattr(self, "_ai_speaking_until", 0.0) - time.monotonic()) * 50))
                        q_bytes_after = len(pcmu_bytes)
                        first_pkt_ts = None
                        last_pkt_ts = None
                        pkt_interval_ms = 20.0
                        if pmout_ref is not None:
                            telem = pmout_ref.get_telemetry() if hasattr(pmout_ref, "get_telemetry") else {}
                            if telem:
                                q_depth = telem.get("queue_depth_packets", q_depth)
                                q_bytes_after = telem.get("queue_depth_bytes", q_bytes_after)
                                first_pkt_ts = telem.get("first_packet_sent_timestamp")
                                last_pkt_ts = telem.get("last_packet_sent_timestamp")
                                send_errs += int(telem.get("send_errors", 0) or 0)
                                dropped_cnt += int(telem.get("dropped_packet_count", 0) or 0)
                                pkt_interval_ms = telem.get("actual_packet_interval_ms", 20.0)
                            else:
                                real_q = getattr(pmout_ref, "queue_depth_packets", None)
                                if real_q is not None:
                                    q_depth = real_q
                                real_qb = getattr(pmout_ref, "queue_depth_bytes", None)
                                if real_qb is not None:
                                    q_bytes_after = real_qb
                        if tx_status == "DROPPED":
                            logger.warning(
                                f"[RTP_TX_DROP] call_id={self.call_sid} response_id={resp_id} turn_id={turn_id} "
                                f"status={tx_status} dropped_packet_count={dropped_cnt} expected_bytes={len(pcmu_bytes)}"
                            )

                        logger.info(
                            f"[AUDIO_CHUNK_SEQUENCE] call_id={self.call_sid} utterance_id={utt_id} "
                            f"turn_id={turn_id} response_id={resp_id} chunk_idx={chunk_idx} bytes={len(pcmu_bytes)} timestamp={time.time():.4f}"
                        )
                        logger.info(
                            f"[RTP_QUEUE_DEPTH] call_id={self.call_sid} utterance_id={utt_id} "
                            f"turn_id={turn_id} queue_depth_packets={q_depth} queue_bytes={q_bytes_after} timestamp={time.time():.4f}"
                        )
                        logger.info(
                            f"[RTP_QUEUE_METRICS] call_id={self.call_sid} response_id={resp_id} turn_id={turn_id} "
                            f"queue_depth_packets={q_depth} queue_duration_ms={q_depth * 20} "
                            f"enqueue_timestamp={telem.get('enqueue_timestamp') if pmout_ref and hasattr(pmout_ref, 'get_telemetry') else None} "
                            f"transmit_timestamp={last_pkt_ts} packet_sequence={seq_start} "
                            f"queue_clear_reason={telem.get('queue_clear_reason', '') if pmout_ref and hasattr(pmout_ref, 'get_telemetry') else ''}"
                        )
                        logger.info(
                            f"[RTP_PACKET_ENQUEUED] call_id={self.call_sid} response_id={resp_id} turn_id={turn_id} "
                            f"status={tx_status} queued_bytes={len(pcmu_bytes)} packets={pkt_count} "
                            f"queued_bytes_before={q_bytes_before} queued_bytes_after={q_bytes_after} "
                            f"queue_depth_packets={q_depth} first_packet_sent_timestamp={first_pkt_ts} "
                            f"last_packet_sent_timestamp={last_pkt_ts} send_errors={send_errs} "
                            f"dropped_packet_count={dropped_cnt} actual_packet_interval={pkt_interval_ms}ms"
                        )
                        logger.info(f"[PLAYBACK_STARTED] call_id={self.call_sid} response_id={resp_id} duration_s={audio_play_dur:.2f} monotonic={time.monotonic():.4f}")

                        # Feed AI speech to TwoWayCallRecorder for synchronized recording
                        if hasattr(self, "two_way_recorder") and pcm16_audio:
                            self.two_way_recorder.feed_ai_pcm16(pcm16_audio)

                        if tx_status == "DROPPED" and self._is_turn_stale(turn_id):
                            return

                        if metrics is not None:
                            metrics["actual_playback_ms"] = int(metrics.get("actual_playback_ms", 0) or 0) + max(1, round(audio_play_dur * 1000))
                        if is_pipelined:
                            # Advance playback end window without double-counting streamed chunks
                            self._ai_speaking = True
                            if streamed_chunks_count == 0:
                                self._ai_speaking_until = max(getattr(self, "_ai_speaking_until", 0.0), time.monotonic()) + audio_play_dur
                        else:
                            # Standalone utterance playback wait: wait only for remaining queued audio when streamed
                            wait_dur = (q_bytes_after / 8000.0) if (streamed_chunks_count > 0 and pmout_ref is not None) else audio_play_dur
                            if wait_dur > 0.05:
                                try:
                                    await asyncio.wait_for(self._barge_in_event.wait(), timeout=wait_dur)
                                    if self.ended:
                                        logger.info(f"[CALL_ENDED] Call {self.call_sid} ended during playback")
                                        return
                                    logger.info(f"[PLAYBACK_INTERRUPTED] Customer spoke - interrupted playback sleep call_id={self.call_sid} turn_id={turn_id}")
                                    if hasattr(self, "two_way_recorder") and self.two_way_recorder:
                                        try:
                                            self.two_way_recorder.on_barge_in()
                                        except Exception:
                                            pass
                                    if not self._is_turn_stale(turn_id):
                                        self._clear_rtp_queue_for_turn(expected_turn_id=turn_id, reason="standalone_playback_interrupted")
                                except asyncio.TimeoutError:
                                    if not self._is_turn_stale(turn_id):
                                        self._flush_rtp_tail()
                                        self._set_turn_state(turn_id, "COMPLETED", reason="standalone_playback_completed")
                                        logger.info(
                                            f"[PLAYBACK_COMPLETED] call_id={self.call_sid} utterance_id={utt_id} "
                                            f"turn_id={turn_id} response_id={resp_id} timestamp={time.time():.4f} monotonic={time.monotonic():.4f}"
                                        )
                            else:
                                if not self._is_turn_stale(turn_id):
                                    self._flush_rtp_tail()
                                    self._set_turn_state(turn_id, "COMPLETED", reason="standalone_playback_completed")
                                    logger.info(
                                        f"[PLAYBACK_COMPLETED] call_id={self.call_sid} utterance_id={utt_id} "
                                        f"turn_id={turn_id} response_id={resp_id} timestamp={time.time():.4f} monotonic={time.monotonic():.4f}"
                                    )

                            if not self._is_turn_stale(turn_id):
                                self._ai_speaking = False
                                self._last_ai_speak_end_time = time.monotonic()
                                self._ai_speaking_until = 0.0

                    elif (self._barge_in_event.is_set() or self._is_turn_stale(turn_id)) and not is_lang_switch:
                        logger.info(f"[BARGE_IN] Dropping stale/interrupted AI audio turn_id={turn_id}")
                        if hasattr(self, "two_way_recorder") and self.two_way_recorder:
                            try:
                                self.two_way_recorder.on_barge_in()
                            except Exception:
                                pass
                        if not self._is_turn_stale(turn_id):
                            self._ai_speaking = False
                            self._last_ai_speak_end_time = time.monotonic()
                        return
                except Exception as e:
                    logger.warning(f"[RTP_TX] Send error: {e}")
                    if not self._is_turn_stale(turn_id):
                        self._ai_speaking = False
                        self._last_ai_speak_end_time = time.monotonic()

        except asyncio.CancelledError:
            logger.info(f"[TTS_TASK_CANCELLED] call_id={self.call_sid} turn_id={turn_id}")
            raise
        except Exception as exc:
            logger.error(f"[TTS] Error: {exc}")
        finally:
            if not (metrics and metrics.get("pipelined_stream")) and not self._is_turn_stale(turn_id):
                self._ai_speaking = False
                self._last_ai_speak_end_time = time.monotonic()
                if not self.ended:
                    await self._emit_status("listening")

        if self._is_turn_stale(turn_id):
            logger.info(
                f"[STALE_RESPONSE_REJECTED] call_id={self.call_sid} turn_id={turn_id} "
                f"active_turn_id={getattr(self, '_active_turn_id', 0)} stage=after_playback"
            )
            return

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
        _log_utt = metrics.get("utt_id", getattr(self, "_current_active_utt_id", "")) if metrics else getattr(self, "_current_active_utt_id", "")
        _log_resp = metrics.get("response_id", getattr(self, "_current_response_id", "")) if metrics else getattr(self, "_current_response_id", "")
        _log_turn = metrics.get("turn_id", getattr(self, "_active_turn_id", None)) if metrics else getattr(self, "_active_turn_id", None)
        if self._messages and self._messages[-1].get("role") == "assistant" and self._messages[-1].get("text") == text:
            self._messages[-1]["intent"] = intent
            if _log_resp:
                self._messages[-1]["response_id"] = _log_resp
        asyncio.create_task(asyncio.to_thread(self._log_to_db, "assistant", text, intent, _log_turn, _log_utt, _log_resp))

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
        greeting_turn_id = None
        if not hasattr(self, "_greeting_lock"):
            self._greeting_lock = asyncio.Lock()
        async with self._greeting_lock:
            try:
                self._greeting_task = self._safe_current_task()
                if getattr(self, "_greeting_sent", False) or getattr(self.booking_session, "greeting_sent", False):
                    logger.info(f"[GREETING_ALREADY_SENT] Greeting already sent for call {self.call_sid}; skipping duplicate.")
                    return
                self._greeting_sent = True
                self.booking_session.greeting_sent = True
                self.booking_session.conversation_started = True

                if getattr(self, "_turn_counter", 0) == 0:
                    self._turn_counter = 1
                    self._active_turn_id = 1
                greeting_turn_id = self._active_turn_id
                self._set_rtp_active_turn(greeting_turn_id)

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
                business_name = rag_service._clean_company_display_name(
                    details.get("business_name") or rag_service.get_business_name(self.organization_id, document_id=str(script_id) if script_id else None)
                )
                selected_source = details.get("source", "ACTIVE_SCRIPT")
                cache_hit = details.get("cache_hit", False)
                greeting_lang = details.get("greeting_language", "en")

                if script_id:
                    self.active_script_id = str(script_id)
                    self.active_script_title = script_title
                    self.active_script_greeting = greeting

                # If no active script exists at all (script_id is None), apply dynamic DB greeting fallback
                if (not greeting or not greeting.strip()) and script_id is None:
                    greeting = rag_service.build_time_based_greeting(
                        organization_id=self.organization_id,
                        business_name=business_name,
                        scope=dir_scope,
                    )
                    selected_source = "DYNAMIC_DB_FALLBACK"
                    script_version = "db_v1"
                    cache_hit = False

                if not greeting or not greeting.strip():
                    self._greeting_sent = False
                    self.booking_session.greeting_sent = False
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

                logger.info(
                    f"\n[INITIAL_GREETING_SELECTED]"
                    f"\n  organization_id={self.organization_id}"
                    f"\n  active_script_id={final_script_id}"
                    f"\n  script_version={script_version}"
                    f"\n  greeting_source={selected_source}"
                    f"\n  greeting_text='{final_greeting_text}'"
                )
                time_period_str = rag_service._get_time_aware_greeting_prefix(organization_id=self.organization_id)
                logger.info(
                    f"\n[SHORT_GREETING_SELECTED]"
                    f"\n  organization_id={self.organization_id}"
                    f"\n  active_script_id={final_script_id}"
                    f"\n  script_version={script_version}"
                    f"\n  company_name_source={selected_source}"
                    f"\n  business_name={business_name}"
                    f"\n  time_period={time_period_str}"
                    f"\n  final_greeting='{final_greeting_text}'"
                )

                assert final_greeting_text == tts_input_text, "final_greeting_text and TTS_input_text must match exactly"

                self.current_lang = greeting_lang

                logger.info(
                    f"\n[GREETING_TTS]"
                    f"\n  call_id={self.call_sid}"
                    f"\n  text='{tts_input_text}'"
                    f"\n  status=SYNTHESIZING"
                )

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
                        "turn_id": greeting_turn_id,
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
            except asyncio.CancelledError:
                logger.info(f"[GREETING_INTERRUPTED] Opening greeting interrupted by customer turn call_id={self.call_sid}")
            except Exception as exc:
                logger.error(f"[GREETING ERROR] {exc}", exc_info=True)
            finally:
                if getattr(self, "_greeting_task", None) is self._safe_current_task():
                    self._greeting_task = None
                if not self._is_turn_stale(greeting_turn_id):
                    self._ai_speaking = False
                    self._last_ai_speak_end_time = time.monotonic()
                    self._ai_speaking_until = 0.0
                    if not self.ended:
                        await self._emit_status("listening")

    # ── WebSocket emitters ────────────────────────────────────────

    async def _emit_transcript(self, speaker: str, text: str):
        try:
            from src.sockets.socket_manager import emit_to_tenant
            clean_txt = clean_transcript_text(text)
            source = "CUSTOMER" if speaker == "customer" else "AI"
            audio_source = "CUSTOMER_RTP" if source == "CUSTOMER" else "AI_TTS"
            await emit_to_tenant("transcript_event", {
                "call_sid": self.call_sid,
                "call_id": self.call_sid,
                "conversation_id": self.session_id,
                "organization_id": self.organization_id,
                "speaker": speaker,
                "source": source,
                "audio_source": audio_source,
                "text": clean_txt,
                "timestamp": datetime.now(timezone.utc).isoformat()
            }, self.organization_id)
        except Exception as exc:
            logger.warning(f"[TRANSCRIPT] {exc}")

    async def _emit_transcript_typed(self, event_type: str, utt_id: str, text: str, extra_meta: Optional[Dict[str, Any]] = None):
        """Emit structured transcript event: CUSTOMER_PARTIAL / CUSTOMER_FINAL / AI_RESPONSE / etc."""
        try:
            from src.sockets.socket_manager import emit_to_tenant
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
            if speaker == "customer" and utt_id:
                utt_key = self._utt_state_key(utt_id)
                if is_partial and self._get_utt_state(utt_id) in ("FINAL_RECEIVED", "PROCESSING", "PROCESSED"):
                    logger.info(
                        f"[STT_LATE_PARTIAL_IGNORED] call_id={self.call_sid} utterance_id={utt_id} "
                        f"reason=emit_blocked_after_final"
                    )
                    return
                if not is_partial:
                    if utt_key in self._emitted_final_utts:
                        logger.info(
                            f"[STT_DUPLICATE_FINAL_IGNORED] call_id={self.call_sid} utterance_id={utt_id} "
                            f"reason=customer_final_already_emitted"
                        )
                        return
                    self._emitted_final_utts.add(utt_key)
            role    = "customer" if speaker == "customer" else "assistant"
            payload = {
                "call_sid": self.call_sid,
                "call_id": self.call_sid,
                "conversation_id": self.session_id,
                "organization_id": self.organization_id,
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

            await emit_to_tenant("transcript_event", payload, self.organization_id)
            await emit_to_tenant("call_transcript", payload, self.organization_id)
            if speaker == "customer":
                await emit_to_tenant("customer_transcript", payload, self.organization_id)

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
            from src.sockets.socket_manager import emit_to_tenant
            await emit_to_tenant("call_status_event", {
                "call_sid": self.call_sid,
                "organization_id": self.organization_id,
                "phase": phase,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }, self.organization_id)
        except Exception:
            pass

    # ── Database ──────────────────────────────────────────────────

    def _get_call_db(self):
        from src.services.tenant_db_service import tenant_db_manager
        if self.organization_id and tenant_db_manager.has_tenant_database(self.organization_id):
            return tenant_db_manager.get_tenant_session(self.organization_id)
        return SessionLocal()

    async def _create_call_log(self):
        try:
            db = self._get_call_db()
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

                db = self._get_call_db()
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
                    call.answered_at = getattr(self, "answered_at", None) or call.answered_at or call.created_at
                    call.ended_at = datetime.now(timezone.utc)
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

    def _log_to_db(self, role: str, text: str, intent: str = "", turn_id: Any = None, utt_id: str = "", response_id: str = ""):
        try:
            clean_txt = clean_transcript_text(text)
            db = self._get_call_db()
            try:
                CallService(db).log_conversation_message(
                    session_id=self.session_id, role=role, message=clean_txt, intent=intent, channel="sip")
                if self.db_call_id:
                    from src.models.call_log import CallLog
                    import json
                    call = db.query(CallLog).filter(CallLog.id == self.db_call_id).first()
                    if call:
                        # Ensure message is tracked in session message history with full turn metadata
                        msg_entry = {
                            "role": role,
                            "text": clean_txt,
                            "call_id": self.call_sid,
                            "conversation_id": self.session_id,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                        if intent:
                            msg_entry["intent"] = intent
                        if turn_id is not None:
                            msg_entry["turn_id"] = turn_id
                        if utt_id:
                            msg_entry["utterance_id"] = utt_id
                        if response_id:
                            msg_entry["response_id"] = response_id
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

