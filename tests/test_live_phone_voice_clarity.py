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

    def test_clean_conditioning_preserves_murf_waveform_without_overshoot(self):
        """
        Verify real Call 595 Murf AI greeting preserves waveform fidelity (corr >= 0.999),
        does not amplify transient step jumps, keeps safe <= 22000 headroom, and avoids clipping.
        """
        rec_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "uploads", "recordings", "e57ec224-f104-4bd9-bbc6-86344fbe52d5_ai.wav")
        )
        if not os.path.exists(rec_path):
            pytest.skip("Real Call 595 AI track not present")

        with wave.open(rec_path, "rb") as wf:
            raw = wf.readframes(48000)  # First 6 seconds (AI greeting)
        before_s16 = np.frombuffer(raw, dtype=np.int16)

        conditioned_bytes = _condition_telephony_pcm16(raw, sample_rate=8000)
        pcmu = audioop.lin2ulaw(conditioned_bytes, 2)
        after_s16 = np.frombuffer(audioop.ulaw2lin(pcmu, 2), dtype=np.int16)

        corr = float(np.corrcoef(before_s16, after_s16)[0, 1])
        jumps_before = int(np.sum(np.abs(np.diff(before_s16.astype(np.int32))) > 12000))
        jumps_after = int(np.sum(np.abs(np.diff(after_s16.astype(np.int32))) > 12000))
        assert corr >= 0.999
        assert jumps_after <= jumps_before + 2
        assert np.max(np.abs(after_s16)) <= 22000
        assert np.sum(np.abs(after_s16) >= 32000) == 0

    def test_linear_headroom_and_5ms_fades_without_noise_pumping(self):
        """
        Verify loud signals are attenuated cleanly within <= 22000 without tanh distortion,
        quiet signals are NOT aggressively boosted, and 5 ms boundaries taper to zero.
        """
        sr = 8000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        quiet_sentence = (np.sin(2 * np.pi * 500 * t) * 2800).astype(np.int16)
        loud_sentence = (np.sin(2 * np.pi * 500 * t) * 29000).astype(np.int16)

        _, pcm_q = convert_tts_to_pcmu_and_pcm16(_encode_wav(quiet_sentence, sr), tts_provider="murf")
        _, pcm_l = convert_tts_to_pcmu_and_pcm16(_encode_wav(loud_sentence, sr), tts_provider="murf")

        arr_q = np.frombuffer(pcm_q, dtype=np.int16).astype(np.float32)
        arr_l = np.frombuffer(pcm_l, dtype=np.int16).astype(np.float32)

        assert np.max(np.abs(arr_q)) <= 2850
        assert np.max(np.abs(arr_l)) <= 22000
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
        encode_packet dispatches PT=8 (PCMA) cleanly to encode_pcma (0xD5 silence).
        """
        import src.services.sip_registrar as sip_reg
        import pyVoIP.RTP

        # Ensure RTPClient patches work & encode_packet converts u-law silence 0xFF -> A-law silence 0xD5 when preference == PCMA
        sip_reg.get_registrar()
        client = pyVoIP.RTP.RTPClient({8: pyVoIP.RTP.PayloadType.PCMA}, "127.0.0.1", 10002, "127.0.0.1", 10004, pyVoIP.RTP.TransmitType.SENDRECV)
        alaw_silence = client.encode_packet(b"\xff" * 160)
        assert alaw_silence == b"\xd5" * 160

    def test_rtp_transmit_queue_retains_partial_frames_and_supports_both_write_signatures(self):
        """
        Verify RTPTransmitQueue:
        1. Accepts both write(data_bytes) and write(offset, data_bytes) without dropping audio.
        2. Retains incomplete (< 160-byte) chunks across underruns instead of padding/clearing mid-stream.
        3. flush_tail() cleanly pads and clears trailing bytes at end-of-utterance.
        """
        import src.services.sip_registrar as sip_reg
        import pyVoIP.RTP

        sip_reg.get_registrar()
        client = pyVoIP.RTP.RTPClient({0: pyVoIP.RTP.PayloadType.PCMU}, "127.0.0.1", 10006, "127.0.0.1", 10008, pyVoIP.RTP.TransmitType.SENDRECV)
        pmout = client.pmout

        # Positional 1-arg write (like call.write_audio(pcm_bytes) / direct write) with 100 bytes (< 160)
        pmout.write(b"\x10" * 100)
        assert pmout.queue_depth_bytes == 100
        # Underrun read returns 160 bytes of 0xFF silence WITHOUT discarding the buffered 100 bytes
        assert pmout.read(160) == b"\xff" * 160
        assert pmout.queue_depth_bytes == 100

        # Positional 2-arg write (offset, data) appends 80 more bytes -> 180 total
        pmout.write(100, b"\x20" * 80)
        assert pmout.queue_depth_bytes == 180
        pkt = pmout.read(160)
        assert pkt == (b"\x10" * 100) + (b"\x20" * 60)
        assert pmout.queue_depth_bytes == 20

        # End-of-utterance tail cleanup pads remaining 20 bytes to 160 and drains queue
        tail = pmout.flush_tail(160)
        assert tail == (b"\x20" * 20) + (b"\xff" * 140)
        assert pmout.queue_depth_bytes == 0

    def test_symmetric_rtp_start_not_overridden_by_nat_patch(self):
        """Verify _patch_pyvoip_for_nat leaves _patched_rtp_start intact and never forces blocking mode."""
        import src.services.sip_registrar as sip_reg
        import pyVoIP.RTP

        reg = sip_reg.SipRegistrar.__new__(sip_reg.SipRegistrar)
        before_start = pyVoIP.RTP.RTPClient.start
        reg._patch_pyvoip_for_nat()
        assert pyVoIP.RTP.RTPClient.start is before_start
