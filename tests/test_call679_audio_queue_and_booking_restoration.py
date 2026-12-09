import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.services.booking_state_service import BookingSession, BookingState, booking_state_service
from src.services.murf_tts import murf_tts
from src.services.sip_call_handler import SipCallSession


def _drive_coro(coro):
    result = None
    while True:
        try:
            yielded = coro.send(result)
        except StopIteration as stop:
            return stop.value
        if asyncio.iscoroutine(yielded):
            result = _drive_coro(yielded)
        elif hasattr(yielded, "__await__"):
            result = _drive_coro(yielded.__await__())
        else:
            result = yielded


def _make_sip_with_rtp(call_sid: str = "sip_out_49c14d495b"):
    import src.services.sip_registrar  # noqa: F401 - applies RTPTransmitQueue patch
    import pyVoIP.RTP

    client = pyVoIP.RTP.RTPClient.__new__(pyVoIP.RTP.RTPClient)
    pyVoIP.RTP.RTPClient.__init__(client, [], "127.0.0.1", 10000, "127.0.0.1", 10002, None)
    with patch("src.services.sip_call_handler.DeepgramStreamingSession"):
        sess = SipCallSession(call_sid=call_sid, organization_id=1)
    sess.pyvoip_call = SimpleNamespace(RTPClients=[client])
    sess.audio_send_callback = lambda b: client.pmout.write(b)
    return sess, client


def test_01_02_long_tts_queue_telemetry_and_continuous_fifo_transmission():
    sess, client = _make_sip_with_rtp("call-679-1")
    client.pmout.set_active_turn(1)
    chunk_a = b"\x11" * 160
    chunk_b = b"\x22" * 160
    client.pmout.write_for_turn(chunk_a * 300 + chunk_b * 267, turn_id=1)  # 567 packets = 90,720B
    telem = client.pmout.get_telemetry()
    assert telem["queue_depth_packets"] == 567
    assert telem["queue_duration_ms"] == 567 * 20
    assert telem["enqueue_timestamp"] is not None

    # FIFO order preserved
    assert client.pmout.read(160) == chunk_a
    for _ in range(299):
        client.pmout.read(160)
    assert client.pmout.read(160) == chunk_b


def test_03_04_hello_checkin_and_genuine_barge_in_clears_queue(caplog):
    sess, client = _make_sip_with_rtp("call-679-3")
    t1 = _drive_coro(sess._begin_turn_preemption("First turn", {"utt_id": "utt_1"}))
    sess._set_turn_state(t1, "PLAYING", reason="rtp_first_packet")
    client.pmout.set_active_turn(t1)
    client.pmout.write_for_turn(b"\x33" * (160 * 50), turn_id=t1)
    sess._ai_speaking = True

    with caplog.at_level(logging.INFO):
        sess._trigger_barge_in("customer_barge_in", new_turn_id=t1 + 1, utt_id="utt_2", transcript_preview="Hello?")

    assert sess._get_turn_state(t1) == "INTERRUPTED"
    assert client.pmout.queue_depth_packets == 0
    assert client.pmout.get_telemetry()["queue_clear_reason"] == "customer_barge_in"
    assert "[CALL_STATE_TRANSITION]" in caplog.text


def test_05_06_resumes_listening_and_no_stale_audio_from_prev_turn():
    sess, client = _make_sip_with_rtp("call-679-5")
    t1 = _drive_coro(sess._begin_turn_preemption("Turn 1", {"utt_id": "utt_1"}))
    client.pmout.write_for_turn(b"\x44" * (160 * 10), turn_id=t1)
    sess._set_turn_state(t1, "COMPLETED", reason="playback_completed")
    sess._ai_speaking = False
    sess._ai_speaking_until = 0.0

    # Next turn preemption clears any leftover stale packets from t1
    t2 = _drive_coro(sess._begin_turn_preemption("Turn 2", {"utt_id": "utt_2"}))
    assert t2 > t1
    assert client.pmout.queue_depth_packets == 0


def test_07_08_phone_number_extraction_not_overwritten_by_caller_id():
    bs = BookingSession(session_id="call-679-phone")
    bs.caller_phone = "9342319301"
    bs.patient_name = "Hudayah Namakodi"
    bs.date = "2026-12-28"
    bs.time = "1:30 PM"
    bs.availability_verified = True
    bs.state = BookingState.COLLECTING_PHONE
    bs.last_asked_field = "contact_number"

    # Before caller provides phone, caller_phone must NOT be auto-assigned
    r1 = booking_state_service.process_booking_turn("I have already told.", bs)
    assert bs.contact_number != "9342319301"

    # Caller provides "(998) 352-3921"
    r2 = booking_state_service.process_booking_turn("(998) 352-3921", bs)
    assert bs.contact_number == "9983523921"
    assert bs.booking_data.get("raw_phone_transcript") == "(998) 352-3921"
    assert bs.state == BookingState.COLLECTING_EMAIL


def test_09_10_incomplete_name_response_and_murf_preserved():
    bs = BookingSession(session_id="call-679-name")
    bs.state = BookingState.COLLECTING_PATIENT_NAME
    bs.last_asked_field = "patient_name"
    resp = booking_state_service.process_booking_turn("I am.", bs)
    assert bs.state == BookingState.COLLECTING_PATIENT_NAME
    assert "full name" in resp.lower()
    assert "which date" not in resp.lower()

    _, voice, model = murf_tts.get_credentials()
    assert voice == "en-IN-isha"
    assert model == "GEN3"
