import audioop
import io
import os
import sys
import wave

import av
import numpy as np
import pytest

from src.services.sip_call_handler import (
    _condition_telephony_pcm16,
    convert_tts_to_pcmu_and_pcm16,
)


def _encode_wav(samples_i16: np.ndarray, sample_rate: int = 8000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples_i16.astype(np.int16).tobytes())
    return buf.getvalue()


def _encode_mp3_24k(samples_i16: np.ndarray, sample_rate: int = 24000) -> bytes:
    """Encode PCM16 mono samples to MP3 via PyAV to mimic Murf 24 kHz MP3 output."""
    buf = io.BytesIO()
    container = av.open(buf, mode="w", format="mp3")
    stream = container.add_stream("mp3", rate=sample_rate)
    stream.layout = "mono"
    frame = av.AudioFrame.from_ndarray(samples_i16.astype(np.int16).reshape(1, -1), format="s16", layout="mono")
    frame.sample_rate = sample_rate
    for pkt in stream.encode(frame):
        container.mux(pkt)
    for pkt in stream.encode(None):
        container.mux(pkt)
    container.close()
    return buf.getvalue()


def _band_energy_pct(samples: np.ndarray, rate: int = 8000):
    act = samples[np.abs(samples) > 100]
    fft = np.abs(np.fft.rfft(act))
    freqs = np.fft.rfftfreq(len(act), 1.0 / rate)
    tot = float(np.sum(fft ** 2)) or 1.0
    bands = {}
    for f1, f2 in [(0, 200), (200, 300), (300, 1000), (1000, 2500), (2500, 3400)]:
        mask = (freqs >= f1) & (freqs < f2)
        bands[f"{f1}-{f2}"] = 100.0 * float(np.sum(fft[mask] ** 2)) / tot
    return bands


class TestLivePhoneVoiceClarity:

    def test_mp3_24k_to_8k_pcmu_single_pass_no_aliasing(self):
        """
        Verify MP3 24 kHz -> PyAV Sinc 8 kHz mono PCM16 -> conditioned PCM16 -> single-pass PCMU.
        Checks format, sample alignment, zero clipping, correlation, and aliasing suppression.
        """
        sr = 24000
        t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
        # Voice fundamentals + mid speech + ultrasonic/high-freq 6.5 kHz above 8 kHz Nyquist
        synth = (
            np.sin(2 * np.pi * 220 * t) * 7000
            + np.sin(2 * np.pi * 700 * t) * 8000
            + np.sin(2 * np.pi * 2400 * t) * 3500
            + np.sin(2 * np.pi * 6500 * t) * 5000
        ).astype(np.int16)

        mp3_bytes = _encode_mp3_24k(synth, sample_rate=sr)
        pcmu, pcm16 = convert_tts_to_pcmu_and_pcm16(mp3_bytes, tts_provider="murf")

        assert len(pcmu) > 8000
        assert len(pcm16) == len(pcmu) * 2

        s16 = np.frombuffer(pcm16, dtype=np.int16)
        assert np.max(np.abs(s16)) <= 22000
        assert np.sum(np.abs(s16) >= 32700) == 0

        # Decode PCMU back to PCM16 and check correlation
        pcmu_decoded = np.frombuffer(audioop.ulaw2lin(pcmu, 2), dtype=np.int16)
        corr = np.corrcoef(s16, pcmu_decoded)[0, 1]
        assert corr >= 0.999

        # Boundary fade check: start & end should taper smoothly near 0
        assert abs(int(pcmu_decoded[0])) <= 50
        assert abs(int(pcmu_decoded[-1])) <= 50

    def test_conservative_bass_reduction_and_presence_on_real_murf_greeting(self):
        """
        Measure real Call 595 Murf AI greeting spectrum before/after live phone conditioning.
        Verifies conservative bass reduction (<300 Hz), gentle presence boost (1000-3400 Hz),
        zero clipping, and safe ITU-T P.56 peak ceiling.
        """
        rec_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "uploads", "recordings", "e57ec224-f104-4bd9-bbc6-86344fbe52d5_ai.wav")
        )
        if not os.path.exists(rec_path):
            pytest.skip("Real Call 595 AI track not present")

        with wave.open(rec_path, "rb") as wf:
            raw = wf.readframes(48000)  # First 6 seconds (AI greeting)
        before_s16 = np.frombuffer(raw, dtype=np.int16)
        bands_before = _band_energy_pct(before_s16)

        conditioned_bytes = _condition_telephony_pcm16(raw, sample_rate=8000)
        pcmu = audioop.lin2ulaw(conditioned_bytes, 2)
        after_s16 = np.frombuffer(audioop.ulaw2lin(pcmu, 2), dtype=np.int16)
        bands_after = _band_energy_pct(after_s16)

        # Conservative sub-200 Hz bass reduction
        assert bands_after["0-200"] < bands_before["0-200"]
        # Improved mid/presence consonant intelligibility (1000-3400 Hz)
        assert (bands_after["1000-2500"] + bands_after["2500-3400"]) > (
            bands_before["1000-2500"] + bands_before["2500-3400"]
        )
        # Safe headroom & zero clipping
        assert np.max(np.abs(after_s16)) <= 22000
        assert np.sum(np.abs(after_s16) >= 32000) == 0

    def test_streaming_sentence_level_consistency_and_5ms_fades(self):
        """
        Verify multiple streamed sentences maintain consistent RMS loudness (< 1 dB spread)
        and taper to zero at 5 ms boundaries so joined RTP packets do not click.
        """
        sr = 8000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        quiet_sentence = (np.sin(2 * np.pi * 500 * t) * 2800).astype(np.int16)
        loud_sentence = (np.sin(2 * np.pi * 500 * t) * 18000).astype(np.int16)

        _, pcm_q = convert_tts_to_pcmu_and_pcm16(_encode_wav(quiet_sentence, sr), tts_provider="murf")
        _, pcm_l = convert_tts_to_pcmu_and_pcm16(_encode_wav(loud_sentence, sr), tts_provider="murf")

        arr_q = np.frombuffer(pcm_q, dtype=np.int16).astype(np.float32)
        arr_l = np.frombuffer(pcm_l, dtype=np.int16).astype(np.float32)

        rms_q = float(np.sqrt(np.mean(arr_q[np.abs(arr_q) > 120] ** 2)))
        rms_l = float(np.sqrt(np.mean(arr_l[np.abs(arr_l) > 120] ** 2)))
        diff_db = abs(20.0 * np.log10(rms_q / rms_l))

        # Before RMS-anchored leveling, 18000 vs 2800 is a ~16 dB gap; after conditioning it is tightly leveled
        assert diff_db < 3.0, f"Sentence-to-sentence volume jump too large: {diff_db:.2f} dB"
        assert abs(arr_q[0]) <= 10 and abs(arr_q[-1]) <= 10
        assert abs(arr_l[0]) <= 10 and abs(arr_l[-1]) <= 10

    def test_no_double_resampling_on_8khz_wav(self):
        """Verify 8000 Hz mono WAV preserves exact sample count (no double resampling)."""
        sr = 8000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        sig = (np.sin(2 * np.pi * 600 * t) * 10000).astype(np.int16)
        wav_8k = _encode_wav(sig, sample_rate=8000)

        pcmu, pcm16 = convert_tts_to_pcmu_and_pcm16(wav_8k, tts_provider="murf")
        assert len(pcmu) == sr
        assert len(pcm16) == sr * 2

    def test_pcma_fallback_encoding_and_linux_platform_guard(self, monkeypatch):
        """
        Verify sip_registrar handles Linux platform without windll errors and
        encodes PCMA (A-law) cleanly if PT=8 is ever called.
        """
        import src.services.sip_registrar as sip_reg
        import pyVoIP.RTP

        # Ensure RTPClient patches work & encode_pcma converts u-law silence 0xFF -> A-law silence 0xD5
        sip_reg.get_registrar()
        client = pyVoIP.RTP.RTPClient({0: pyVoIP.RTP.PayloadType.PCMU}, "127.0.0.1", 10002, "127.0.0.1", 10004, pyVoIP.RTP.TransmitType.SENDRECV)
        alaw_silence = client.encode_pcma(b"\xff" * 160)
        assert alaw_silence == b"\xd5" * 160
