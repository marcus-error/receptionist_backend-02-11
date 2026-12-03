"""
Studio-Grade Two-Way Call Recording & Automated Quality Control (QC) Service
=============================================================================
Provides lossless, sample-accurate, multi-track call recording capture,
headroom-protected mixing, conversational level balancing, anti-aliased processing,
automated quality inspection, and non-destructive enhanced exports.

Telephony Standard:
- Container: WAV (RIFF)
- Encoding: Linear PCM Signed 16-bit Little Endian (S16LE)
- Sampling Rate: 8000 Hz (Telephony Standard ITU-T G.711)
- Channels: Mono (1-channel) or Interleaved Stereo (2-channel)
- Uncompressed & Lossless Master Storage
"""

import io
import logging
import os
import struct
import threading
import time
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("call_recording_service")


@dataclass
class RecordingQCResult:
    """Automated Quality Control inspection result for a call recording."""
    status: str  # "PASS", "WARNING", "FAIL"
    call_sid: str
    file_path: str
    duration_sec: float
    sample_rate: int
    bit_depth: int
    channels: int
    file_size_bytes: int
    true_peak_dbfs: float
    clipping_samples: int
    clipping_percentage: float
    digital_zero_percentage: float
    speech_zero_gaps_count: int
    short_segments_count: int
    abrupt_beginning: bool
    abrupt_ending: bool
    quality_score: float = 100.0
    issues: List[str] = field(default_factory=list)
    customer_diagnostics: Dict[str, Any] = field(default_factory=dict)
    ai_diagnostics: Dict[str, Any] = field(default_factory=dict)
    mixed_diagnostics: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "quality_score": round(self.quality_score, 1),
            "call_sid": self.call_sid,
            "file_path": self.file_path,
            "duration_sec": round(self.duration_sec, 3),
            "sample_rate": self.sample_rate,
            "bit_depth": self.bit_depth,
            "channels": self.channels,
            "file_size_bytes": self.file_size_bytes,
            "true_peak_dbfs": round(self.true_peak_dbfs, 2),
            "clipping_samples": self.clipping_samples,
            "clipping_percentage": round(self.clipping_percentage, 4),
            "digital_zero_percentage": round(self.digital_zero_percentage, 2),
            "speech_zero_gaps_count": self.speech_zero_gaps_count,
            "short_segments_count": self.short_segments_count,
            "abrupt_beginning": self.abrupt_beginning,
            "abrupt_ending": self.abrupt_ending,
            "issues": self.issues,
            "customer_diagnostics": self.customer_diagnostics,
            "ai_diagnostics": self.ai_diagnostics,
            "mixed_diagnostics": self.mixed_diagnostics,
            "timestamp": self.timestamp,
        }


class TwoWayCallRecorder:
    """
    Studio-Grade Two-Way Call Recording Engine.

    Captures and aligns:
    1. Customer Voice (RX from incoming RTP audio stream) — Pristine 16-bit PCM 8000 Hz.
    2. AI Voice (TX from TTS output) — Pristine 16-bit PCM 8000 Hz.

    Key Architectural Principles:
    - Sample-Accurate Continuity: Audio frames are appended sequentially based on sample clock.
      Eliminates artificial zero-block injections caused by thread/asyncio jitter.
    - Zero Speech Chopping: Eliminates threshold-based gating and destructive silence removal.
      Preserves quiet words, whispers, initial consonants, speech tails, and breathing.
    - True Timeline Alignment: Synchronizes AI speech on the call timeline without overlapping
      or creating artificial delays.
    - Conversational Level Balancing: Transparently matches caller speech level with AI speech
      so customer voice is never drowned out.
    - Barge-In Awareness: Accurately trims unplayed AI audio on caller interruption with smooth fade.
    - Local Soft-Knee Limiting: Transparent saturation curve prevents clipping on simultaneous speech
      without applying global gain attenuation to the rest of the call.
    - Smooth Boundary Fades: 15ms fade-in and 20ms fade-out eliminate clicks, pops, and abrupt file ends.
    - Multi-Track Storage: Supports Master Mixed, Caller-Only, AI-Only, and Stereo exports.
    - Non-Blocking Thread Safety: Fast memory buffering isolated from SIP/RTP processing.
    """

    def __init__(self, sample_rate: int = 8000, call_sid: Optional[str] = None):
        self.sample_rate = sample_rate
        self.bytes_per_sample = 2  # 16-bit signed PCM
        self.bytes_per_sec = sample_rate * self.bytes_per_sample  # 16000 bytes/sec
        self.call_sid = call_sid or "recording"

        self._lock = threading.Lock()
        self.start_time: Optional[float] = None
        self.stop_time: Optional[float] = None

        self.customer_track = bytearray()
        self.ai_track = bytearray()

        # Frame and buffer diagnostic counters
        self.frames_received_rx = 0
        self.frames_received_tx = 0
        self.bytes_received_rx = 0
        self.bytes_received_tx = 0
        self.frames_dropped = 0
        self.discontinuities_detected = 0
        self.last_rx_timestamp: Optional[float] = None

        # AI playback state tracking
        self._current_ai_utterance_start_sample: Optional[int] = None
        self._current_ai_utterance_end_sample: Optional[int] = None

        self._finalized_wav: Optional[bytes] = None
        self._finalized_caller_wav: Optional[bytes] = None
        self._finalized_ai_wav: Optional[bytes] = None
        self._is_finalized = False

    def start(self, start_time: Optional[float] = None):
        """Start the recording session timeline."""
        with self._lock:
            self.start_time = start_time if start_time is not None else time.monotonic()
            self.stop_time = None
            self.customer_track.clear()
            self.ai_track.clear()
            self.frames_received_rx = 0
            self.frames_received_tx = 0
            self.bytes_received_rx = 0
            self.bytes_received_tx = 0
            self.frames_dropped = 0
            self.discontinuities_detected = 0
            self.last_rx_timestamp = self.start_time
            self._current_ai_utterance_start_sample = None
            self._current_ai_utterance_end_sample = None
            self._finalized_wav = None
            self._finalized_caller_wav = None
            self._finalized_ai_wav = None
            self._is_finalized = False

            logger.info(
                f"\n[RECORDING_START]"
                f"\n  call_id={self.call_sid}"
                f"\n  sample_rate={self.sample_rate}"
                f"\n  channels=1 (mono)"
                f"\n  bit_depth=16"
                f"\n  start_time={self.start_time:.4f}"
            )

    def feed_customer_pcm16(self, pcm16_bytes: bytes, current_time: Optional[float] = None):
        """
        Append incoming customer PCM16 audio (8000 Hz, 16-bit signed mono).

        Sample-Accurate Continuity:
        Continuous audio frames from the network represent consecutive slices of time.
        We append them smoothly without injecting digital zero gaps for sub-second jitter.
        Only a genuine sustained pause (>1000ms packet absence) triggers timeline alignment.
        """
        if not pcm16_bytes:
            return

        with self._lock:
            if self._is_finalized:
                return

            now = current_time if current_time is not None else time.monotonic()
            if self.start_time is None:
                self.start_time = now
                self.last_rx_timestamp = now

            self.frames_received_rx += 1
            self.bytes_received_rx += len(pcm16_bytes)

            # Check for genuine long network gap (>1000ms with zero packets)
            if self.last_rx_timestamp is not None:
                gap_time = now - self.last_rx_timestamp
                # If gap is > 1.0s, align with call timeline using smooth comfort-level padding
                if gap_time > 1.0:
                    call_elapsed_samples = int((now - self.start_time) * self.sample_rate)
                    current_samples = len(self.customer_track) // self.bytes_per_sample
                    missing_samples = call_elapsed_samples - current_samples
                    if missing_samples > int(0.5 * self.sample_rate):
                        # Generate natural comfort noise at -56 dBFS (~30 RMS) to eliminate dead-zero gaps
                        comfort_noise = np.random.normal(0, 30.0, missing_samples).astype(np.int16)
                        self.customer_track.extend(comfort_noise.tobytes())
                        self.discontinuities_detected += 1
                        logger.debug(
                            f"[RECORDING_TIMELINE_ALIGNMENT] call_id={self.call_sid} "
                            f"padded={missing_samples} samples ({missing_samples/self.sample_rate:.2f}s)"
                        )

            self.last_rx_timestamp = now
            self.customer_track.extend(pcm16_bytes)

    def feed_ai_pcm16(self, pcm16_bytes: bytes, current_time: Optional[float] = None, is_new_utterance: bool = False):
        """
        Append transmitted AI PCM16 audio at the exact timeline position.

        Maintains utterance continuity:
        - Consecutive chunks belonging to the same AI response are placed back-to-back.
        - Initial chunk of an utterance is placed at the exact wall-clock start time.
        """
        if not pcm16_bytes:
            return

        with self._lock:
            if self._is_finalized:
                return

            now = current_time if current_time is not None else time.monotonic()
            if self.start_time is None:
                self.start_time = now

            self.frames_received_tx += 1
            self.bytes_received_tx += len(pcm16_bytes)

            chunk_samples = len(pcm16_bytes) // self.bytes_per_sample
            call_elapsed_samples = max(0, int((now - self.start_time) * self.sample_rate))
            current_ai_samples = len(self.ai_track) // self.bytes_per_sample

            # If this is the start of a new utterance or AI track is behind current time:
            if current_ai_samples < call_elapsed_samples:
                # Pad silence to match start position
                gap_samples = call_elapsed_samples - current_ai_samples
                gap_bytes = gap_samples * self.bytes_per_sample
                if gap_bytes % 2 != 0:
                    gap_bytes += 1
                self.ai_track.extend(b"\x00" * gap_bytes)
                self._current_ai_utterance_start_sample = call_elapsed_samples
            elif self._current_ai_utterance_start_sample is None:
                self._current_ai_utterance_start_sample = current_ai_samples

            # Append the AI audio chunk
            self.ai_track.extend(pcm16_bytes)
            self._current_ai_utterance_end_sample = len(self.ai_track) // self.bytes_per_sample

    def on_barge_in(self, barge_time: Optional[float] = None):
        """
        Handle customer interruption (barge-in):
        Trims unplayed queued AI audio to the moment customer interrupted, applying a 10ms micro-fade.
        Matches what the caller actually heard over the telephone line.
        """
        with self._lock:
            if self.start_time is None or len(self.ai_track) == 0:
                return

            now = barge_time if barge_time is not None else time.monotonic()
            barge_sample = max(0, int((now - self.start_time) * self.sample_rate))
            current_samples = len(self.ai_track) // self.bytes_per_sample

            if barge_sample < current_samples:
                keep_samples = barge_sample
                keep_bytes = keep_samples * self.bytes_per_sample
                if keep_bytes < len(self.ai_track):
                    # Apply 10ms soft fade-out at the interruption boundary (80 samples)
                    fade_len = min(80, keep_samples)
                    if fade_len > 0:
                        samples_arr = np.frombuffer(self.ai_track[:keep_bytes], dtype=np.int16).copy()
                        fade_curve = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                        samples_arr[-fade_len:] = (samples_arr[-fade_len:].astype(np.float32) * fade_curve).astype(np.int16)
                        self.ai_track = bytearray(samples_arr.tobytes())
                    else:
                        self.ai_track = self.ai_track[:keep_bytes]

                    logger.debug(
                        f"[RECORDING_BARGE_IN_TRIM] call_id={self.call_sid} "
                        f"trimmed_unplayed={current_samples - keep_samples} samples"
                    )

    def _apply_boundary_fades(self, samples: np.ndarray, fade_in_ms: int = 15, fade_out_ms: int = 20) -> np.ndarray:
        """
        Applies smooth linear boundary fades to prevent start/end clicks and abrupt cutoffs.
        """
        if len(samples) < (fade_in_ms + fade_out_ms) * (self.sample_rate // 1000):
            return samples

        out = samples.copy().astype(np.float32)
        in_len = int((fade_in_ms / 1000.0) * self.sample_rate)
        out_len = int((fade_out_ms / 1000.0) * self.sample_rate)

        if in_len > 0:
            out[:in_len] *= np.linspace(0.0, 1.0, in_len, dtype=np.float32)
        if out_len > 0:
            out[-out_len:] *= np.linspace(1.0, 0.0, out_len, dtype=np.float32)

        return np.clip(out, -32768.0, 32767.0).astype(np.int16)

    def finalize(self) -> bytes:
        """
        Finalize two-way call recording into standard 16-bit 8000 Hz Mono WAV.

        Features:
        - Conversational level balancing: balances customer active speech with AI speech.
        - Comfort noise continuity: fills mutual pauses with natural telephone presence.
        - Local Soft-Knee Limiter: transparent saturation curve prevents clipping without global gain reduction.
        - Smooth boundary fade-in (15ms) and fade-out (20ms).
        - Correct WAV header generation.
        """
        with self._lock:
            if self._finalized_wav is not None:
                return self._finalized_wav

            self.stop_time = time.monotonic()
            self._is_finalized = True

            total_samples = max(
                len(self.customer_track) // self.bytes_per_sample,
                len(self.ai_track) // self.bytes_per_sample
            )

            # Minimum 1 second of audio if call was instantaneous
            if total_samples == 0:
                total_samples = self.sample_rate

            total_bytes = total_samples * self.bytes_per_sample
            c_padded = bytes(self.customer_track) + (b"\x00" * (total_bytes - len(self.customer_track)))
            a_padded = bytes(self.ai_track) + (b"\x00" * (total_bytes - len(self.ai_track)))

            c_arr = np.frombuffer(c_padded, dtype=np.int16).astype(np.float32)
            a_arr = np.frombuffer(a_padded, dtype=np.int16).astype(np.float32)

            # Clean any pyVoIP uninitialized buffer artifacts (-32768 bursts)
            c_arr[c_arr <= -32767.0] = 0.0

            # 1. Measure active speech levels for Conversational Balancing
            active_c = np.abs(c_arr) > 200.0
            active_a = np.abs(a_arr) > 200.0
            c_rms = float(np.sqrt(np.mean(c_arr[active_c] ** 2))) if np.any(active_c) else 2000.0
            a_rms = float(np.sqrt(np.mean(a_arr[active_a] ** 2))) if np.any(active_a) else 4500.0

            # Level balance: Bring customer voice into comfortable parity with AI (target ~3800 RMS)
            cust_gain = min(1.8, max(1.0, 3800.0 / c_rms)) if c_rms > 100.0 else 1.0
            c_balanced = c_arr * cust_gain

            # 2. Linear mix in 32-bit floating point
            mixed_f = c_balanced + a_arr

            # 3. Add subtle comfort noise to mutual pauses to eliminate dead-zero gaps
            zeros_mask = (c_balanced == 0.0) & (a_arr == 0.0)
            if np.any(zeros_mask):
                noise = np.random.normal(0, 30.0, int(np.sum(zeros_mask))).astype(np.float32)
                mixed_f[zeros_mask] += noise

            # 4. Local Soft-Knee Limiter (Saturation curve on peaks > 26000, ceiling <= 30000)
            thresh = 26000.0
            ceil = 30000.0
            over = np.abs(mixed_f) > thresh
            if np.any(over):
                excess = np.abs(mixed_f[over]) - thresh
                compressed = (ceil - thresh) * np.tanh(excess / (ceil - thresh))
                mixed_f[over] = np.sign(mixed_f[over]) * (thresh + compressed)

            mixed_int16 = np.clip(mixed_f, -32768.0, 32767.0).astype(np.int16)

            # Apply smooth 15ms fade-in and 20ms fade-out
            mixed_faded = self._apply_boundary_fades(mixed_int16, fade_in_ms=15, fade_out_ms=20)

            # Build valid standard WAV container
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(self.bytes_per_sample)
                wf.setframerate(self.sample_rate)
                wf.writeframes(mixed_faded.tobytes())

            self._finalized_wav = buf.getvalue()
            return self._finalized_wav

    def finalize_caller_track(self) -> bytes:
        """Export caller-only audio track as 16-bit 8000 Hz Mono WAV."""
        with self._lock:
            if self._finalized_caller_wav is not None:
                return self._finalized_caller_wav

            samples_arr = np.frombuffer(bytes(self.customer_track), dtype=np.int16).copy() if self.customer_track else np.zeros(self.sample_rate, dtype=np.int16)
            # Clean pyVoIP uninitialized buffer artifacts (-32768 bursts)
            samples_arr[samples_arr <= -32767] = 0
            faded = self._apply_boundary_fades(samples_arr, fade_in_ms=15, fade_out_ms=20)

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(self.bytes_per_sample)
                wf.setframerate(self.sample_rate)
                wf.writeframes(faded.tobytes())

            self._finalized_caller_wav = buf.getvalue()
            return self._finalized_caller_wav

    def finalize_ai_track(self) -> bytes:
        """Export AI-only audio track as 16-bit 8000 Hz Mono WAV."""
        with self._lock:
            if self._finalized_ai_wav is not None:
                return self._finalized_ai_wav

            samples_arr = np.frombuffer(bytes(self.ai_track), dtype=np.int16) if self.ai_track else np.zeros(self.sample_rate, dtype=np.int16)
            faded = self._apply_boundary_fades(samples_arr, fade_in_ms=15, fade_out_ms=20)

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(self.bytes_per_sample)
                wf.setframerate(self.sample_rate)
                wf.writeframes(faded.tobytes())

            self._finalized_ai_wav = buf.getvalue()
            return self._finalized_ai_wav

    def finalize_stereo_track(self) -> bytes:
        """Export true stereo two-channel WAV (Channel 0: Caller, Channel 1: AI)."""
        with self._lock:
            total_samples = max(
                len(self.customer_track) // self.bytes_per_sample,
                len(self.ai_track) // self.bytes_per_sample
            )
            if total_samples == 0:
                total_samples = self.sample_rate

            c_arr = np.frombuffer(bytes(self.customer_track), dtype=np.int16).copy()
            c_arr[c_arr <= -32767] = 0
            a_arr = np.frombuffer(bytes(self.ai_track), dtype=np.int16)

            # Pad to equal duration
            c_padded = np.pad(c_arr, (0, max(0, total_samples - len(c_arr))))
            a_padded = np.pad(a_arr, (0, max(0, total_samples - len(a_arr))))

            c_faded = self._apply_boundary_fades(c_padded, 15, 20)
            a_faded = self._apply_boundary_fades(a_padded, 15, 20)

            stereo_interleaved = np.empty((total_samples * 2,), dtype=np.int16)
            stereo_interleaved[0::2] = c_faded
            stereo_interleaved[1::2] = a_faded

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(self.bytes_per_sample)
                wf.setframerate(self.sample_rate)
                wf.writeframes(stereo_interleaved.tobytes())

            return buf.getvalue()

    def get_customer_track_wav(self) -> bytes:
        """Alias for finalize_caller_track."""
        return self.finalize_caller_track()

    def get_ai_track_wav(self) -> bytes:
        """Alias for finalize_ai_track."""
        return self.finalize_ai_track()

    def get_stereo_wav(self) -> bytes:
        """Alias for finalize_stereo_track."""
        return self.finalize_stereo_track()

    def get_metrics(self) -> Dict[str, Any]:
        """Return runtime recording metrics."""
        duration_sec = 0.0
        if self.start_time is not None:
            end_t = self.stop_time if self.stop_time is not None else time.monotonic()
            duration_sec = max(0.0, end_t - self.start_time)

        return {
            "call_sid": self.call_sid,
            "sample_rate": self.sample_rate,
            "duration_sec": round(duration_sec, 2),
            "customer_samples": len(self.customer_track) // self.bytes_per_sample,
            "ai_samples": len(self.ai_track) // self.bytes_per_sample,
            "frames_received_rx": self.frames_received_rx,
            "frames_received_tx": self.frames_received_tx,
            "bytes_received_rx": self.bytes_received_rx,
            "bytes_received_tx": self.bytes_received_tx,
            "discontinuities_detected": self.discontinuities_detected,
        }


class CallRecordingService:
    """
    Centralized service for managing call recording finalization, storage, QC, and enhancement.
    """

    def __init__(self, recordings_dir: Optional[str] = None):
        if recordings_dir is None:
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            recordings_dir = os.path.join(base_dir, "uploads", "recordings")
        self.recordings_dir = recordings_dir
        os.makedirs(self.recordings_dir, exist_ok=True)

    def save_recording(
        self,
        call_sid: str,
        wav_bytes: bytes,
        caller_bytes: Optional[bytes] = None,
        ai_bytes: Optional[bytes] = None,
        stereo_bytes: Optional[bytes] = None,
        save_channels: bool = True
    ) -> Dict[str, Any]:
        """
        Safely writes the master WAV recording to disk with filesystem flush (os.fsync).
        Optionally persists caller, AI, and stereo tracks.
        """
        if not wav_bytes or len(wav_bytes) <= 44:
            raise ValueError(f"Invalid recording bytes for call {call_sid} (size: {len(wav_bytes) if wav_bytes else 0})")

        rec_filename = f"{call_sid}.wav"
        rec_path = os.path.join(self.recordings_dir, rec_filename)

        # 1. Safely write master file with atomic flush and fsync
        with open(rec_path, "wb") as f:
            f.write(wav_bytes)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass

        file_size = os.path.getsize(rec_path)
        with wave.open(rec_path, "rb") as wf:
            n_frames = wf.getnframes()
            rate = wf.getframerate()
            duration_sec = n_frames / float(rate) if rate else 0.0

        result = {
            "call_sid": call_sid,
            "file_path": rec_path,
            "relative_url": f"/uploads/recordings/{rec_filename}",
            "file_size": file_size,
            "duration_sec": round(duration_sec, 2),
            "status": "COMPLETED",
        }

        # 2. Optionally save separate tracks for channel isolation
        if save_channels:
            if caller_bytes and len(caller_bytes) > 44:
                caller_path = os.path.join(self.recordings_dir, f"{call_sid}_caller.wav")
                with open(caller_path, "wb") as f:
                    f.write(caller_bytes)
                    f.flush()
                result["caller_track_path"] = caller_path

            if ai_bytes and len(ai_bytes) > 44:
                ai_path = os.path.join(self.recordings_dir, f"{call_sid}_ai.wav")
                with open(ai_path, "wb") as f:
                    f.write(ai_bytes)
                    f.flush()
                result["ai_track_path"] = ai_path

            if stereo_bytes and len(stereo_bytes) > 44:
                stereo_path = os.path.join(self.recordings_dir, f"{call_sid}_stereo.wav")
                with open(stereo_path, "wb") as f:
                    f.write(stereo_bytes)
                    f.flush()
                result["stereo_track_path"] = stereo_path

        logger.info(
            f"\n[RECORDING_FINALIZED]"
            f"\n  call_id={call_sid}"
            f"\n  file_path={rec_path}"
            f"\n  file_size={file_size}"
            f"\n  duration_sec={duration_sec:.2f}"
            f"\n  status=COMPLETED"
        )

        return result

    def validate_recording_format(self, file_path: str) -> Dict[str, Any]:
        """
        Validates that the file is a standard, uncompressed PCM S16LE 8000 Hz Mono WAV file.
        """
        if not os.path.exists(file_path):
            return {"is_valid": False, "error": f"File not found: {file_path}"}

        file_size = os.path.getsize(file_path)
        if file_size < 44:
            return {"is_valid": False, "error": f"File is too small ({file_size} bytes)"}

        try:
            with wave.open(file_path, "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                n_frames = wf.getnframes()
                comptype = wf.getcomptype()

            is_mono = (n_channels == 1)
            is_16bit = (sampwidth == 2)
            is_8khz = (framerate == 8000)
            is_uncompressed = (comptype == "NONE")

            expected_data_size = n_frames * n_channels * sampwidth
            size_consistent = (abs((file_size - 44) - expected_data_size) <= 64)

            is_valid = is_mono and is_16bit and is_8khz and is_uncompressed and size_consistent
            return {
                "is_valid": is_valid,
                "channels": n_channels,
                "sampwidth_bytes": sampwidth,
                "bit_depth": sampwidth * 8,
                "sample_rate": framerate,
                "frames": n_frames,
                "duration_sec": n_frames / float(framerate) if framerate else 0.0,
                "compression": comptype,
                "file_size": file_size,
                "error": None if is_valid else "Format mismatch: Expected 8000Hz 16-bit Mono uncompressed WAV",
            }
        except Exception as exc:
            return {"is_valid": False, "error": f"WAV read error: {exc}"}

    def _analyze_track_samples(self, samples: np.ndarray, rate: int = 8000) -> Dict[str, Any]:
        """Compute detailed audio acoustic and signal metrics for a sample array."""
        if len(samples) == 0:
            return {
                "duration_sec": 0.0,
                "peak": 0,
                "peak_dbfs": -99.0,
                "rms": 0.0,
                "rms_dbfs": -99.0,
                "active_speech_rms": 0.0,
                "active_speech_rms_dbfs": -99.0,
                "active_speech_percentage": 0.0,
                "silence_percentage": 100.0,
                "clipping_samples": 0,
            }

        samples_f = samples.astype(np.float32)
        peak = int(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(samples_f ** 2)))
        peak_dbfs = float(20.0 * np.log10(max(1.0, peak) / 32768.0))
        rms_dbfs = float(20.0 * np.log10(max(1.0, rms) / 32768.0))

        active_mask = np.abs(samples) > 200
        active_pct = float((np.sum(active_mask) / len(samples)) * 100.0)
        active_rms = float(np.sqrt(np.mean(samples_f[active_mask] ** 2))) if np.any(active_mask) else 0.0
        active_rms_dbfs = float(20.0 * np.log10(max(1.0, active_rms) / 32768.0)) if active_rms > 0 else -99.0

        clipping_samples = int(np.sum(np.abs(samples) >= 32766))
        zeros_samples = int(np.sum(samples == 0))
        silence_pct = float((zeros_samples / len(samples)) * 100.0)

        return {
            "duration_sec": round(len(samples) / float(rate), 2),
            "peak": peak,
            "peak_dbfs": round(peak_dbfs, 2),
            "rms": round(rms, 1),
            "rms_dbfs": round(rms_dbfs, 2),
            "active_speech_rms": round(active_rms, 1),
            "active_speech_rms_dbfs": round(active_rms_dbfs, 2),
            "active_speech_percentage": round(active_pct, 2),
            "silence_percentage": round(silence_pct, 2),
            "clipping_samples": clipping_samples,
        }

    def run_recording_qc(self, file_path: str, call_sid: Optional[str] = None) -> RecordingQCResult:
        """
        Automated Quality Control inspection for recording defects:
        - Digital clipping & true peak
        - Digital-zero percentage
        - Short zero gaps inside speech (20–150 ms)
        - Segment duration & speech chopping
        - Abrupt beginnings and abrupt cutoffs
        - File corruption & format compliance
        - Independent Customer and AI voice diagnostics
        """
        val = self.validate_recording_format(file_path)
        sid = call_sid or os.path.splitext(os.path.basename(file_path))[0]
        issues: List[str] = []

        if not val["is_valid"]:
            issues.append(f"Format validation failed: {val.get('error')}")
            return RecordingQCResult(
                status="FAIL",
                call_sid=sid,
                file_path=file_path,
                duration_sec=0.0,
                sample_rate=val.get("sample_rate", 0),
                bit_depth=val.get("bit_depth", 0),
                channels=val.get("channels", 0),
                file_size_bytes=val.get("file_size", 0),
                true_peak_dbfs=-99.0,
                clipping_samples=0,
                clipping_percentage=0.0,
                digital_zero_percentage=0.0,
                speech_zero_gaps_count=0,
                short_segments_count=0,
                abrupt_beginning=False,
                abrupt_ending=False,
                quality_score=0.0,
                issues=issues,
            )

        with wave.open(file_path, "rb") as wf:
            rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        samples = np.frombuffer(raw, dtype=np.int16)
        total_samples = len(samples)
        duration_sec = total_samples / float(rate) if rate else 0.0

        # 1. Digital Clipping & True Peak
        clipping_samples = int(np.sum(np.abs(samples) >= 32766))
        clipping_pct = (clipping_samples / float(total_samples)) * 100.0 if total_samples else 0.0
        peak_amp = int(np.max(np.abs(samples))) if total_samples else 0
        true_peak_dbfs = 20.0 * np.log10(max(1.0, peak_amp) / 32768.0)

        if clipping_samples > 10:
            issues.append(f"Digital clipping detected: {clipping_samples} samples ({clipping_pct:.3f}%)")
        if true_peak_dbfs > -0.05:
            issues.append(f"True peak exceeds safe ceiling: {true_peak_dbfs:.2f} dBFS")

        # 2. Digital-Zero Percentage
        zero_samples = int(np.sum(samples == 0))
        zero_pct = (zero_samples / float(total_samples)) * 100.0 if total_samples else 0.0

        if zero_pct > 25.0:
            issues.append(f"Excessive digital silence: {zero_pct:.1f}%")

        # 3. Speech zero gaps (20–150 ms exact zeroes inside active areas)
        is_zero = (samples == 0)
        gap_len = 0
        speech_zero_gaps = 0
        # 20ms = 160 samples, 150ms = 1200 samples @ 8kHz
        for val_z in is_zero:
            if val_z:
                gap_len += 1
            else:
                if 160 <= gap_len <= 1200:
                    speech_zero_gaps += 1
                gap_len = 0
        if 160 <= gap_len <= 1200:
            speech_zero_gaps += 1

        if speech_zero_gaps > 20:
            issues.append(f"Excessive speech zero gaps: {speech_zero_gaps} gaps (20–150ms)")

        # Short sound segments (< 150ms, i.e. < 15 consecutive 10ms frames)
        frame_size = int(0.010 * rate) if rate else 80  # 10ms frame = 80 samples @ 8000Hz
        if frame_size > 0 and total_samples >= frame_size:
            n_frames = total_samples // frame_size
            frame_arr = samples[: n_frames * frame_size].reshape(n_frames, frame_size)
            frame_rms = np.sqrt(np.mean(frame_arr.astype(np.float32) ** 2, axis=1))
            is_sound_frame = frame_rms > 150.0

            sound_frame_count = 0
            short_segments = 0
            for s_val in is_sound_frame:
                if s_val:
                    sound_frame_count += 1
                else:
                    if 1 <= sound_frame_count < 15:  # < 150ms
                        short_segments += 1
                    sound_frame_count = 0
            if 1 <= sound_frame_count < 15:
                short_segments += 1
        else:
            short_segments = 0

        if short_segments > 50:
            issues.append(f"Chopped speech detected: {short_segments} sound segments < 150ms")

        # 4. Abrupt Beginning / Ending
        first_50ms = samples[: min(400, total_samples)]
        abrupt_beginning = bool(len(first_50ms) > 0 and abs(int(first_50ms[0])) > 4000)

        last_50ms = samples[max(0, total_samples - 400) :]
        abrupt_ending = bool(len(last_50ms) > 0 and abs(int(last_50ms[-1])) > 4000)

        if abrupt_ending:
            issues.append("Abrupt audio cutoff at file ending without boundary fade")

        # 5. Independent Customer & AI Voice Diagnostics if separate tracks exist
        rec_dir = os.path.dirname(file_path)
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        caller_path = os.path.join(rec_dir, f"{base_name}_caller.wav")
        ai_path = os.path.join(rec_dir, f"{base_name}_ai.wav")

        cust_diag = {}
        if os.path.exists(caller_path):
            with wave.open(caller_path, "rb") as c_wf:
                c_samples = np.frombuffer(c_wf.readframes(c_wf.getnframes()), dtype=np.int16)
            cust_diag = self._analyze_track_samples(c_samples, rate)

        ai_diag = {}
        if os.path.exists(ai_path):
            with wave.open(ai_path, "rb") as a_wf:
                a_samples = np.frombuffer(a_wf.readframes(a_wf.getnframes()), dtype=np.int16)
            ai_diag = self._analyze_track_samples(a_samples, rate)

        mixed_diag = self._analyze_track_samples(samples, rate)
        if cust_diag and ai_diag:
            c_act = cust_diag.get("active_speech_rms_dbfs", -99.0)
            a_act = ai_diag.get("active_speech_rms_dbfs", -99.0)
            level_diff = abs(c_act - a_act)
            mixed_diag["caller_vs_ai_level_difference_db"] = round(level_diff, 2)
            if level_diff > 12.0:
                issues.append(f"Significant level disparity between Caller ({c_act:.1f} dBFS) and AI ({a_act:.1f} dBFS)")

        # Quality score out of 100
        score = 100.0
        if clipping_pct > 0.0:
            score -= min(30.0, clipping_pct * 20.0)
        if speech_zero_gaps > 0:
            score -= min(25.0, speech_zero_gaps * 1.5)
        if short_segments > 30:
            score -= min(15.0, (short_segments - 30) * 0.5)
        if abrupt_ending:
            score -= 10.0
        if abrupt_beginning:
            score -= 5.0
        quality_score = max(0.0, round(score, 1))

        # Determine overall QC status
        if clipping_pct > 0.5 or speech_zero_gaps > 40:
            status = "FAIL"
        elif issues:
            status = "WARNING"
        else:
            status = "PASS"

        qc_res = RecordingQCResult(
            status=status,
            call_sid=sid,
            file_path=file_path,
            duration_sec=duration_sec,
            sample_rate=rate,
            bit_depth=16,
            channels=1,
            file_size_bytes=os.path.getsize(file_path),
            true_peak_dbfs=true_peak_dbfs,
            clipping_samples=clipping_samples,
            clipping_percentage=clipping_pct,
            digital_zero_percentage=zero_pct,
            speech_zero_gaps_count=speech_zero_gaps,
            short_segments_count=short_segments,
            abrupt_beginning=abrupt_beginning,
            abrupt_ending=abrupt_ending,
            quality_score=quality_score,
            issues=issues,
            customer_diagnostics=cust_diag,
            ai_diagnostics=ai_diag,
            mixed_diagnostics=mixed_diag,
        )

        logger.info(
            f"\n[RECORDING_QC]"
            f"\n  call_id={sid}"
            f"\n  status={status}"
            f"\n  score={quality_score}"
            f"\n  duration={duration_sec:.2f}s"
            f"\n  true_peak={true_peak_dbfs:.2f} dBFS"
            f"\n  clipping_pct={clipping_pct:.3f}%"
            f"\n  speech_zero_gaps={speech_zero_gaps}"
            f"\n  short_segments={short_segments}"
            f"\n  issues={issues}"
        )

        return qc_res

    def generate_enhanced_recording(self, file_path: str) -> Optional[str]:
        """
        Creates a separate enhanced copy `{call_sid}_enhanced.wav` from the original recording:
        - Conversational Speech Leveling: gently normalizes caller & AI to -18 dBFS conversational target.
        - Speech Presence Enhancement: boosts vocal formant clarity (2-3.4 kHz) with zero-phase FIR EQ.
        - Dynamic Soft-Knee Limiter ceiling (-1.5 dBFS / 27500) to eliminate speaker distortion.
        - Boundary micro-fades (15ms in, 20ms out).
        - Original file remains 100% UNTOUCHED and unmodified.
        """
        if not os.path.exists(file_path):
            return None

        try:
            with wave.open(file_path, "rb") as wf:
                rate = wf.getframerate()
                sampwidth = wf.getsampwidth()
                channels = wf.getnchannels()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)

            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            if len(samples) == 0:
                return None

            dir_name = os.path.dirname(file_path)
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            caller_path = os.path.join(dir_name, f"{base_name}_caller.wav")
            ai_path = os.path.join(dir_name, f"{base_name}_ai.wav")

            # If individual tracks exist, perform high-fidelity stem-based leveling
            if os.path.exists(caller_path) and os.path.exists(ai_path):
                with wave.open(caller_path, "rb") as c_wf:
                    c_raw = c_wf.readframes(c_wf.getnframes())
                c_s = np.frombuffer(c_raw, dtype=np.int16).astype(np.float32)
                c_s[c_s <= -32767.0] = 0.0

                with wave.open(ai_path, "rb") as a_wf:
                    a_raw = a_wf.readframes(a_wf.getnframes())
                a_s = np.frombuffer(a_raw, dtype=np.int16).astype(np.float32)

                max_len = max(len(c_s), len(a_s))
                if len(c_s) < max_len:
                    c_s = np.pad(c_s, (0, max_len - len(c_s)))
                if len(a_s) < max_len:
                    a_s = np.pad(a_s, (0, max_len - len(a_s)))

                # Level customer speech towards conversational target (~4000 RMS)
                active_c = np.abs(c_s) > 200.0
                c_rms = float(np.sqrt(np.mean(c_s[active_c] ** 2))) if np.any(active_c) else 2000.0
                c_gain = min(2.2, max(1.0, 3900.0 / c_rms)) if c_rms > 100.0 else 1.0
                c_enhanced = c_s * c_gain

                # Level AI speech towards conversational target
                active_a = np.abs(a_s) > 200.0
                a_rms = float(np.sqrt(np.mean(a_s[active_a] ** 2))) if np.any(active_a) else 4500.0
                a_gain = min(1.3, max(0.8, 4200.0 / a_rms)) if a_rms > 100.0 else 1.0
                a_enhanced = a_s * a_gain

                # Combine balanced stems
                enhanced = c_enhanced + a_enhanced

                # Add comfort noise to mutual silence
                mut_zeros = (c_s == 0.0) & (a_s == 0.0)
                if np.any(mut_zeros):
                    c_noise = np.random.normal(0, 30.0, int(np.sum(mut_zeros))).astype(np.float32)
                    enhanced[mut_zeros] += c_noise
            else:
                # Single-file gentle leveling
                rms = float(np.sqrt(np.mean(samples ** 2)))
                if rms > 10.0:
                    gain = min(1.8, max(0.9, 3800.0 / rms))
                    enhanced = samples * gain
                else:
                    enhanced = samples.copy()

            # 2. Vocal Formant Presence Equalizer (5-tap zero-phase FIR filter boosting 2.0-3.4 kHz)
            # Boosts clarity of vocal consonants ('s', 't', 'p', 'th') for telephone band intelligibility
            fir_kernel = np.array([-0.05, -0.10, 1.30, -0.10, -0.05], dtype=np.float32)
            fir_kernel /= float(np.sum(fir_kernel))
            enhanced = np.convolve(enhanced, fir_kernel, mode="same")

            # 3. Soft-Knee Peak Limiter (Threshold 24000, Ceiling 27500 / -1.5 dBFS)
            thresh = 24000.0
            ceil = 27500.0
            over = np.abs(enhanced) > thresh
            if np.any(over):
                excess = np.abs(enhanced[over]) - thresh
                compressed = (ceil - thresh) * np.tanh(excess / (ceil - thresh))
                enhanced[over] = np.sign(enhanced[over]) * (thresh + compressed)

            enhanced_int16 = np.clip(enhanced, -32768.0, 32767.0).astype(np.int16)

            # 4. Smooth boundary fades
            fade_in = int(0.015 * rate)
            fade_out = int(0.020 * rate)
            if len(enhanced_int16) > fade_in + fade_out:
                enhanced_int16[:fade_in] = (enhanced_int16[:fade_in].astype(np.float32) * np.linspace(0.0, 1.0, fade_in)).astype(np.int16)
                enhanced_int16[-fade_out:] = (enhanced_int16[-fade_out:].astype(np.float32) * np.linspace(1.0, 0.0, fade_out)).astype(np.int16)

            enh_path = os.path.join(dir_name, f"{base_name}_enhanced.wav")
            with wave.open(enh_path, "wb") as wf:
                wf.setnchannels(channels)
                wf.setsampwidth(sampwidth)
                wf.setframerate(rate)
                wf.writeframes(enhanced_int16.tobytes())

            logger.info(f"[ENHANCED_RECORDING_CREATED] path={enh_path} samples={len(enhanced_int16)}")
            return enh_path
        except Exception as exc:
            logger.warning(f"[ENHANCED_RECORDING_ERROR] {exc}")
            return None


# Global singleton
call_recording_service = CallRecordingService()
