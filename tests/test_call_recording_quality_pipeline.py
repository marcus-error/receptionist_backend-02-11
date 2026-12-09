import io
import math
import os
import struct
import tempfile
import time
import wave
import numpy as np
import pytest

from src.services.call_recording_service import (
    TwoWayCallRecorder,
    CallRecordingService,
    RecordingQCResult,
)


def generate_tone_pcm16(freq_hz: float, duration_s: float, sample_rate: int = 8000, amplitude: int = 10000) -> bytes:
    """Generate pure sine wave PCM16 bytes."""
    n_samples = int(duration_s * sample_rate)
    samples = []
    for i in range(n_samples):
        val = int(amplitude * math.sin(2 * math.pi * freq_hz * (i / sample_rate)))
        val = max(-32768, min(32767, val))
        samples.append(val)
    return struct.pack(f"<{len(samples)}h", *samples)


class TestCallRecordingQualityPipeline:

    def test_speech_continuity_no_zero_gap_injection(self):
        """
        Verify that packet arrival jitter does NOT inject artificial digital zero gaps
        or split customer speech into <150 ms segments.
        """
        rec = TwoWayCallRecorder(sample_rate=8000, call_sid="test_continuity_001")
        # 1 second of speech divided into small packets (20ms each)
        # Jitter: simulate delays between packets
        packet_dur = 0.02  # 20ms = 160 samples = 320 bytes
        chunk = generate_tone_pcm16(400, packet_dur, 8000, amplitude=12000)

        t_sim = 1000.0
        rec.feed_customer_pcm16(chunk, current_time=t_sim)
        for i in range(1, 25):
            # simulate 10ms - 40ms jitter
            jitter = 0.020 + (0.015 if i % 2 == 0 else -0.005)
            t_sim += jitter
            rec.feed_customer_pcm16(chunk, current_time=t_sim)

        wav_bytes = rec.finalize()
        assert len(wav_bytes) > 44

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            data = wf.readframes(wf.getnframes())
            samples = np.frombuffer(data, dtype=np.int16)

        # Check for digital zero gaps >= 20ms (160 consecutive exact zeros) in speech
        zeros = (samples == 0)
        max_consecutive_zeros = 0
        cur_zeros = 0
        for z in zeros:
            if z:
                cur_zeros += 1
                if cur_zeros > max_consecutive_zeros:
                    max_consecutive_zeros = cur_zeros
            else:
                cur_zeros = 0

        # Boundary fade-in and padding might have a few zeros at the very edges,
        # but within speech there must be NO gap > 160 zeros (20ms)
        assert max_consecutive_zeros < 160, f"Found excessive zero gap of {max_consecutive_zeros} samples"

    def test_quiet_speech_and_whisper_preservation(self):
        """
        Verify that quiet speech (-37 to -45 dBFS) is preserved naturally
        without being chopped or zeroed out.
        """
        rec = TwoWayCallRecorder(sample_rate=8000, call_sid="test_quiet_002")
        # Low amplitude: amplitude = 350 (~ -39 dBFS, well below the old 2400 RMS threshold)
        quiet_chunk = generate_tone_pcm16(300, 0.5, 8000, amplitude=350)

        t0 = 2000.0
        rec.feed_customer_pcm16(quiet_chunk, current_time=t0)
        wav_bytes = rec.finalize()

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            data = wf.readframes(wf.getnframes())
            samples = np.frombuffer(data, dtype=np.int16)

        # Speech should be present and intact
        peak = np.max(np.abs(samples))
        assert peak > 200, f"Expected quiet tone preserved, got peak {peak}"
        rms = np.sqrt(np.mean(samples.astype(np.float32) ** 2))
        assert rms > 100, f"Expected non-zero RMS for quiet tone, got {rms}"

    def test_dynamic_headroom_limiting_dual_speech(self):
        """
        Verify that simultaneous loud caller and loud AI speech does NOT clip (> 32500 peak).
        """
        rec = TwoWayCallRecorder(sample_rate=8000, call_sid="test_headroom_003")
        # Both channels loud: amplitude 24000 each. Linear sum = 48000 (would clip int16 severely)
        loud_chunk = generate_tone_pcm16(440, 1.0, 8000, amplitude=24000)

        t0 = 3000.0
        rec.feed_customer_pcm16(loud_chunk, current_time=t0)
        rec.feed_ai_pcm16(loud_chunk, current_time=t0)

        wav_bytes = rec.finalize()
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            data = wf.readframes(wf.getnframes())
            samples = np.frombuffer(data, dtype=np.int16)

        peak = np.max(np.abs(samples))
        # The soft limiter and scaling should keep the peak cleanly within +/- 30000
        assert peak <= 30000, f"Peak exceeded headroom limit: {peak}"
        # And ensure no hard square wave clipping at 32767
        clipping_samples = np.sum(np.abs(samples) >= 32766)
        assert clipping_samples == 0, f"Found {clipping_samples} clipped samples"

    def test_timeline_synchronization_and_natural_pause(self):
        """
        Verify timeline synchronization when customer speaks, pauses, AI speaks, and customer responds.
        """
        rec = TwoWayCallRecorder(sample_rate=8000, call_sid="test_sync_004")
        t0 = 5000.0

        # Customer speaks from 0.0s to 1.0s
        chunk_c1 = generate_tone_pcm16(300, 1.0, 8000, amplitude=8000)
        rec.feed_customer_pcm16(chunk_c1, current_time=t0)

        # 1.0s of natural conversation pause / silence
        t_ai = t0 + 2.0
        # AI speaks from 2.0s to 4.0s
        chunk_ai = generate_tone_pcm16(600, 2.0, 8000, amplitude=10000)
        rec.feed_ai_pcm16(chunk_ai, current_time=t_ai)

        # Customer speaks again from 4.5s to 5.5s
        t_c2 = t0 + 4.5
        chunk_c2 = generate_tone_pcm16(300, 1.0, 8000, amplitude=8000)
        rec.feed_customer_pcm16(chunk_c2, current_time=t_c2)

        wav_bytes = rec.finalize()
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            n_frames = wf.getnframes()
            dur = n_frames / 8000.0
            data = wf.readframes(n_frames)
            samples = np.frombuffer(data, dtype=np.int16)

        # Total duration should be at least ~5.5s
        assert dur >= 5.0, f"Expected duration >= 5.0s, got {dur}s"

        # Check that AI speech is present at 2.5s (sample 20000)
        ai_region = samples[16000:32000]
        assert np.max(np.abs(ai_region)) > 5000, "AI speech missing in expected timeline window"

    def test_barge_in_ai_audio_trimming_with_microfade(self):
        """
        Verify that barge-in interruption trims queued AI audio with a micro-fade.
        """
        rec = TwoWayCallRecorder(sample_rate=8000, call_sid="test_bargein_005")
        t0 = 6000.0

        # AI queues 3.0 seconds of audio
        ai_chunk = generate_tone_pcm16(500, 3.0, 8000, amplitude=12000)
        rec.feed_ai_pcm16(ai_chunk, current_time=t0)

        # Customer interrupts 0.8s into the AI speech
        t_barge = t0 + 0.8
        rec.on_barge_in(barge_time=t_barge)

        ai_wav = rec.get_ai_track_wav()
        with wave.open(io.BytesIO(ai_wav), "rb") as wf:
            ai_samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

        ai_dur = len(ai_samples) / 8000.0
        # AI audio should be trimmed to ~0.8s (plus/minus small margin), not full 3.0s
        assert 0.75 <= ai_dur <= 0.85, f"Expected AI duration ~0.8s after barge-in, got {ai_dur:.2f}s"

    def test_boundary_fades_and_format_validation(self):
        """
        Verify 15ms fade-in and 20ms fade-out at recording boundaries, and standard format.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            service = CallRecordingService(recordings_dir=tmpdir)
            rec = TwoWayCallRecorder(sample_rate=8000, call_sid="test_format_006")
            chunk = generate_tone_pcm16(400, 1.5, 8000, amplitude=15000)
            rec.feed_customer_pcm16(chunk)
            master_wav = rec.finalize()

            save_res = service.save_recording("test_format_006", master_wav)
            file_path = save_res["file_path"]

            fmt = service.validate_recording_format(file_path)
            assert fmt["is_valid"] is True
            assert fmt["channels"] == 1
            assert fmt["sample_rate"] == 8000
            assert fmt["bit_depth"] == 16
            assert fmt["compression"] == "NONE"

            # Check fade-in at first few samples
            with wave.open(file_path, "rb") as wf:
                samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            assert abs(samples[0]) <= 100, f"Expected smooth fade-in start, got {samples[0]}"
            assert abs(samples[-1]) <= 100, f"Expected smooth fade-out end, got {samples[-1]}"

    def test_channel_separation_tracks(self):
        """
        Verify caller-only, AI-only, and stereo track export.
        """
        rec = TwoWayCallRecorder(sample_rate=8000, call_sid="test_channels_007")
        c_chunk = generate_tone_pcm16(300, 1.0, 8000, amplitude=10000)
        a_chunk = generate_tone_pcm16(700, 1.0, 8000, amplitude=10000)

        rec.feed_customer_pcm16(c_chunk)
        rec.feed_ai_pcm16(a_chunk)

        caller_wav = rec.get_customer_track_wav()
        ai_wav = rec.get_ai_track_wav()
        stereo_wav = rec.get_stereo_wav()

        assert len(caller_wav) > 44
        assert len(ai_wav) > 44
        assert len(stereo_wav) > 44

        with wave.open(io.BytesIO(stereo_wav), "rb") as wf:
            assert wf.getnchannels() == 2
            assert wf.getframerate() == 8000
            assert wf.getsampwidth() == 2

    def test_automated_qc_inspection(self):
        """
        Verify automated QC analyzer scores and defect flags.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            service = CallRecordingService(recordings_dir=tmpdir)
            rec = TwoWayCallRecorder(sample_rate=8000, call_sid="test_qc_008")
            chunk = generate_tone_pcm16(400, 2.0, 8000, amplitude=12000)
            rec.feed_customer_pcm16(chunk)
            master_wav = rec.finalize()

            save_res = service.save_recording("test_qc_008", master_wav)
            qc_result = service.run_recording_qc(save_res["file_path"], call_sid="test_qc_008")

            assert qc_result.status in ("PASS", "WARNING")
            assert qc_result.quality_score >= 80.0
            assert qc_result.clipping_samples == 0
            assert qc_result.speech_zero_gaps_count == 0
            assert qc_result.short_segments_count == 0

    def test_non_destructive_enhanced_copy(self):
        """
        Verify that generate_enhanced_recording creates a distinct enhanced copy
        without altering the master original recording.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            service = CallRecordingService(recordings_dir=tmpdir)
            rec = TwoWayCallRecorder(sample_rate=8000, call_sid="test_enh_009")
            chunk = generate_tone_pcm16(400, 1.5, 8000, amplitude=3000)
            rec.feed_customer_pcm16(chunk)
            master_wav = rec.finalize()

            save_res = service.save_recording("test_enh_009", master_wav)
            orig_path = save_res["file_path"]
            orig_bytes_before = open(orig_path, "rb").read()

            enh_path = service.generate_enhanced_recording(orig_path)
            assert enh_path is not None
            assert os.path.exists(enh_path)
            assert enh_path.endswith("_enhanced.wav")

            # Verify original file was completely untouched
            orig_bytes_after = open(orig_path, "rb").read()
            assert orig_bytes_before == orig_bytes_after

            # Verify enhanced file has higher RMS
            with wave.open(orig_path, "rb") as wf:
                orig_samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
                orig_rms = np.sqrt(np.mean(orig_samples ** 2))

            with wave.open(enh_path, "rb") as wf:
                enh_samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
                enh_rms = np.sqrt(np.mean(enh_samples ** 2))

            assert enh_rms > orig_rms, f"Expected enhanced RMS ({enh_rms}) > orig RMS ({orig_rms})"


def test_recording_service_list_converts_utc_to_ist_once_for_inbound_outbound_and_handles_missing():
    from datetime import datetime, timedelta, timezone
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from src.config.database import Base
    from src.models.call_log import CallLog, CallType
    from src.services.recording_service import RecordingService, _to_ist_datetime

    # 1. Direct timezone helper: naive UTC, aware UTC, and already-IST never double-convert
    ist_tz = timezone(timedelta(hours=5, minutes=30))
    naive_utc = datetime(2026, 12, 7, 11, 29, 46)
    aware_utc = datetime(2026, 12, 7, 11, 29, 46, tzinfo=timezone.utc)
    already_ist = datetime(2026, 12, 7, 16, 59, 46, tzinfo=ist_tz)
    assert _to_ist_datetime(naive_utc).strftime("%Y-%m-%d %H:%M:%S%z") == "2026-12-07 16:59:46+0530"
    assert _to_ist_datetime(aware_utc).strftime("%Y-%m-%d %H:%M:%S%z") == "2026-12-07 16:59:46+0530"
    assert _to_ist_datetime(already_ist).strftime("%Y-%m-%d %H:%M:%S%z") == "2026-12-07 16:59:46+0530"
    assert _to_ist_datetime(None) is None

    # 2. Full DB query verification across inbound, outbound, newly added, and missing-timestamp rows
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        in_row = CallLog(
            organization_id=1,
            call_sid="in_hist_001",
            caller_phone="+919876543210",
            caller_name="Ravi",
            call_type=CallType.INBOUND,
            status="completed",
            created_at=datetime(2026, 12, 7, 11, 29, 46),  # naive UTC -> 16:59:46 IST
            updated_at=datetime(2026, 12, 7, 11, 43, 1),
        )
        out_row = CallLog(
            organization_id=1,
            call_sid="out_hist_002",
            caller_phone="+919111111111",
            caller_name="Outbound -> Priya",
            call_type=CallType.OUTBOUND,
            status="completed",
            created_at=datetime(2026, 12, 6, 19, 40, 15, tzinfo=timezone.utc),  # next day in IST: 2026-12-07 01:10:15 IST
            updated_at=datetime(2026, 12, 6, 19, 42, 0, tzinfo=timezone.utc),
        )
        missing_row = CallLog(
            organization_id=1,
            call_sid="missing_ts_003",
            caller_phone="+919000000000",
            caller_name="Missing TS",
            call_type=CallType.INBOUND,
            status="completed",
        )
        db.add_all([in_row, out_row, missing_row])
        db.commit()
        from sqlalchemy import text
        db.execute(text("UPDATE call_logs SET created_at = NULL, updated_at = NULL WHERE call_sid = 'missing_ts_003'"))
        db.commit()

        svc = RecordingService(db)
        data = svc.list_recordings(organization_id=1, period="annually", page=1, limit=20)
        by_sid = {item["call_sid"]: item for item in data["results"]}

        # Historical inbound & outbound rows reflect original DB timestamps in IST
        assert by_sid["in_hist_001"]["call_date"] == "2026-12-07"
        assert by_sid["in_hist_001"]["start_time"] == "16:59:46"
        assert by_sid["in_hist_001"]["created_at"] == "2026-12-07T16:59:46+05:30"

        assert by_sid["out_hist_002"]["call_date"] == "2026-12-07"
        assert by_sid["out_hist_002"]["start_time"] == "01:10:15"
        assert by_sid["out_hist_002"]["created_at"] == "2026-12-07T01:10:15+05:30"

        # Newly completed call added dynamically shows its actual timestamp after refresh
        new_call = CallLog(
            organization_id=1,
            call_sid="new_call_004",
            caller_phone="+919222222222",
            caller_name="New Caller",
            call_type=CallType.OUTBOUND,
            status="completed",
            created_at=datetime(2026, 12, 7, 12, 35, 10),
        )
        db.add(new_call)
        db.commit()

        refreshed = svc.list_recordings(organization_id=1, period="all")
        ref_by_sid = {item["call_sid"]: item for item in refreshed}
        assert ref_by_sid["new_call_004"]["call_date"] == "2026-12-07"
        assert ref_by_sid["new_call_004"]["start_time"] == "18:05:10"
        assert ref_by_sid["missing_ts_003"]["created_at"] is None
        assert ref_by_sid["missing_ts_003"]["started_at"] is None
        assert ref_by_sid["missing_ts_003"]["call_date"] == ""
        assert ref_by_sid["missing_ts_003"]["start_time"] == ""
    finally:
        db.close()
