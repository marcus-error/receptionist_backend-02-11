"""
Stage-by-Stage Live Phone Voice Clarity Diagnostic Tool (Local & AlmaLinux VPS)
================================================================================
Captures and compares audio quality metrics at every stage of the live AI TX chain:
1. Original TTS Audio (Murf 24 kHz MP3 if reachable, or embedded speech-band synthesis)
2. Decoded Raw 24 kHz PCM16
3. PyAV Sinc-Resampled 8 kHz Mono PCM16 (Unfiltered)
4. Conditioned 8 kHz PCM16 (220 Hz HP + +3.5 dB @ 2500 Hz + RMS Leveling + 5 ms Fades)
5. G.711 PCMU Encoded -> PCMU Decoded Roundtrip + 20 ms RTP Chunk Inspection

Run on local Windows or AlmaLinux VPS inside virtualenv:
    python scripts/verify_live_audio_clarity.py
"""

import audioop
import io
import os
import sys
import wave
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.services.sip_call_handler import _condition_telephony_pcm16, convert_tts_to_pcmu_and_pcm16


def measure_stage(name: str, samples_i16: np.ndarray, rate: int):
    act = samples_i16[np.abs(samples_i16) > 100]
    rms = float(np.sqrt(np.mean(act.astype(np.float64) ** 2))) if len(act) else 0.0
    peak = int(np.max(np.abs(samples_i16))) if len(samples_i16) else 0
    clips = int(np.sum(np.abs(samples_i16) >= 32700))
    rms_db = 20.0 * np.log10(max(rms, 1.0) / 32768.0)
    peak_db = 20.0 * np.log10(max(peak, 1) / 32768.0)

    fft = np.abs(np.fft.rfft(act)) if len(act) > 32 else np.array([1.0])
    freqs = np.fft.rfftfreq(len(act), 1.0 / rate) if len(act) > 32 else np.array([0.0])
    tot = float(np.sum(fft ** 2)) or 1.0
    b_sub = 100.0 * float(np.sum(fft[(freqs >= 0) & (freqs < 200)] ** 2)) / tot
    b_low = 100.0 * float(np.sum(fft[(freqs >= 200) & (freqs < 300)] ** 2)) / tot
    b_mid = 100.0 * float(np.sum(fft[(freqs >= 300) & (freqs < 1000)] ** 2)) / tot
    b_hi = 100.0 * float(np.sum(fft[(freqs >= 1000) & (freqs < 3400)] ** 2)) / tot

    print(
        f"[{name}] rate={rate}Hz samples={len(samples_i16)} "
        f"RMS={rms:.1f} ({rms_db:.2f} dBFS) Peak={peak} ({peak_db:.2f} dBFS) Clips={clips} | "
        f"Bands: <200Hz={b_sub:.1f}% 200-300Hz={b_low:.1f}% 300-1kHz={b_mid:.1f}% 1k-3.4kHz={b_hi:.1f}%"
    )


def main():
    import av

    print("=== ENV CHECK ===")
    print(f"Python: {sys.version.split()[0]} | Platform: {sys.platform} | PyAV: {av.__version__} | NumPy: {np.__version__}")

    # Load test audio: prefer live Murf synthesis if network available, else real Call 595 AI WAV
    test_text = "Thank you for calling Callzenza AI. How may I assist you today?"
    audio_bytes = b""
    source_desc = ""
    try:
        os.environ.pop("PYTEST_CURRENT_TEST", None)
        from src.services.murf_tts import murf_tts
        audio_bytes = murf_tts.synthesize(test_text)
        if audio_bytes and len(audio_bytes) > 1000:
            source_desc = "Live Murf TTS MP3 (24 kHz)"
    except Exception:
        audio_bytes = b""

    if not audio_bytes:
        real_ai_path = os.path.join(ROOT_DIR, "uploads", "recordings", "e57ec224-f104-4bd9-bbc6-86344fbe52d5_ai.wav")
        if os.path.exists(real_ai_path):
            with wave.open(real_ai_path, "rb") as wf:
                raw_8k = wf.readframes(48000)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(8000)
                wf.writeframes(raw_8k)
            audio_bytes = buf.getvalue()
            source_desc = "Call 595 Real Murf AI Greeting (8 kHz WAV)"
        else:
            sr = 24000
            t = np.linspace(0, 2.0, sr * 2, endpoint=False)
            sig = (np.sin(2 * np.pi * 180 * t) * 8000 + np.sin(2 * np.pi * 600 * t) * 7000 + np.sin(2 * np.pi * 2400 * t) * 2000).astype(np.int16)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(sig.tobytes())
            audio_bytes = buf.getvalue()
            source_desc = "Synthetic Speech-Spectrum 24 kHz WAV"

    print(f"\n=== STAGE-BY-STAGE AUDIO TRACE ({source_desc}, {len(audio_bytes)} bytes) ===")

    # Stage 1: Decoded native rate
    container = av.open(io.BytesIO(audio_bytes))
    stream = container.streams.audio[0]
    in_sr = stream.rate or 24000
    dec_chunks = [f.to_ndarray().reshape(-1) for f in container.decode(audio=0)]
    dec_native = np.concatenate(dec_chunks).astype(np.int16)
    measure_stage("1_DECODED_NATIVE", dec_native, in_sr)

    # Stage 2: Unfiltered PyAV Sinc 8 kHz
    c2 = av.open(io.BytesIO(audio_bytes))
    res = av.AudioResampler(format="s16", layout="mono", rate=8000)
    unfiltered_chunks = []
    for f in c2.decode(audio=0):
        for rf in res.resample(f):
            unfiltered_chunks.append(rf.to_ndarray().reshape(-1))
    for rf in res.resample(None):
        unfiltered_chunks.append(rf.to_ndarray().reshape(-1))
    unfiltered_8k = np.concatenate(unfiltered_chunks).astype(np.int16)
    measure_stage("2_RESAMPLED_UNFILTERED", unfiltered_8k, 8000)

    # Stage 3 & 4: Full convert_tts_to_pcmu_and_pcm16 pipeline + PCMU roundtrip
    pcmu_bytes, conditioned_pcm16_bytes = convert_tts_to_pcmu_and_pcm16(audio_bytes, tts_provider="murf")
    cond_8k = np.frombuffer(conditioned_pcm16_bytes, dtype=np.int16)
    measure_stage("3_CONDITIONED_PCM16", cond_8k, 8000)

    pcmu_decoded = np.frombuffer(audioop.ulaw2lin(pcmu_bytes, 2), dtype=np.int16)
    measure_stage("4_PCMU_ROUNDTRIP_RX", pcmu_decoded, 8000)

    # Stage 5: Reconstructed 20ms RTP stream (padded to 160-byte frames with 0xFF silence)
    n_pkts = (len(pcmu_bytes) + 159) // 160
    padded_pcmu = pcmu_bytes + (b"\xff" * ((n_pkts * 160) - len(pcmu_bytes)))
    reconstructed_rtp = np.frombuffer(audioop.ulaw2lin(padded_pcmu, 2), dtype=np.int16)
    corr = float(np.corrcoef(cond_8k, pcmu_decoded)[0, 1]) if len(cond_8k) == len(pcmu_decoded) else 0.0
    print(f"[5_RTP_20MS_STREAM] packets={n_pkts} payload_bytes={len(padded_pcmu)} PCM16<->PCMU_corr={corr:.6f}")


if __name__ == "__main__":
    main()
