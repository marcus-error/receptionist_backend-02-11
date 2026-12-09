import io
import logging
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.services.murf_tts import murf_tts
from src.sockets.voice_socket import _encode_monitor_audio_for_browser, _resolve_and_validate_active_doc


def test_01_raw_ulaw_converted_to_browser_playable_wav():
    raw_ulaw = b"\xff\x7f\xfe\x22" * 400  # 1600 bytes of 8kHz u-law (200ms)
    out_bytes, mime, codec, sr = _encode_monitor_audio_for_browser(raw_ulaw)
    assert mime == "audio/wav"
    assert codec == "pcm_s16le"
    assert sr == 8000
    assert out_bytes[:4] == b"RIFF"
    with wave.open(io.BytesIO(out_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 8000
        assert wf.getnframes() == len(raw_ulaw)


def test_02_existing_wav_and_mp3_preserved_untouched():
    fake_wav = b"RIFF" + b"\x00" * 100
    b_w, m_w, c_w, sr_w = _encode_monitor_audio_for_browser(fake_wav)
    assert b_w == fake_wav
    assert m_w == "audio/wav"
    assert c_w == "pcm_s16le"
    assert sr_w == 8000

    fake_mp3 = b"ID3" + b"\x00" * 100
    b_m, m_m, c_m, sr_m = _encode_monitor_audio_for_browser(fake_mp3)
    assert b_m == fake_mp3
    assert m_m == "audio/mpeg"
    assert c_m == "mp3"
    assert sr_m == 24000


def test_03_active_script_and_kb_resolution_logs_and_tenant_isolation(caplog):
    fake_doc = SimpleNamespace(
        id=6,
        organization_id=1,
        title="Aminoid_AI_Script.pdf",
        ai_usage="Active",
        status="Indexed",
        updated_at="2026-12-09T10:00:00",
    )
    fake_db = MagicMock()
    fake_db.query.return_value.filter.return_value.order_by.return_value.first.return_value = fake_doc

    with patch("src.sockets.voice_socket.SessionLocal", return_value=fake_db), \
         patch("src.sockets.voice_socket.rag_service.get_active_script_metadata", return_value={
             "active_script_id": "6",
             "active_script_name": "Aminoid_AI_Script.pdf",
             "script_version": "4",
             "business_type": "SOFTWARE",
             "booking_type": "SALES_DEMO",
         }):
        with caplog.at_level(logging.INFO):
            doc, meta = _resolve_and_validate_active_doc(1)

    assert doc is fake_doc
    assert meta["business_type"] == "SOFTWARE"
    assert "[ACTIVE_SCRIPT_RESOLVED]" in caplog.text
    assert "[ACTIVE_SCRIPT_VERSION]" in caplog.text
    assert "[ACTIVE_KB_RESOLVED]" in caplog.text

    # Switching org_id without active doc returns (None, None) - no cross-tenant leak
    fake_db2 = MagicMock()
    fake_db2.query.return_value.filter.return_value.order_by.return_value.first.return_value = None
    with patch("src.sockets.voice_socket.SessionLocal", return_value=fake_db2):
        doc2, meta2 = _resolve_and_validate_active_doc(999)
    assert doc2 is None
    assert meta2 is None


def test_04_murf_gen3_en_in_isha_preserved():
    _, voice, model = murf_tts.get_credentials()
    assert voice == "en-IN-isha"
    assert model == "GEN3"


def test_05_shared_emit_monitor_audio_for_fast_path_connection_reassurance(caplog):
    import asyncio
    from unittest.mock import AsyncMock
    from src.sockets.voice_socket import _emit_monitor_audio

    def _drive(coro):
        res = None
        while True:
            try:
                y = coro.send(res)
            except StopIteration as stop:
                return stop.value
            res = _drive(y) if asyncio.iscoroutine(y) else y

    sent_msgs = []
    fake_ws = SimpleNamespace(send_json=AsyncMock(side_effect=lambda p: sent_msgs.append(p)))
    raw_ulaw = b"\xff\x7f\x22\x10" * 500  # 2000 bytes raw ULAW@8000

    with caplog.at_level(logging.INFO):
        ok = _drive(_emit_monitor_audio(
            fake_ws,
            raw_ulaw,
            session_id="ws_2333065959856",
            turn_id="turn_3",
            message_id="msg_3",
            text="Yes, I can hear you clearly! How can I help you today?",
            chunk_index=0,
            is_chunk=False,
        ))

    assert ok is True
    assert "[MONITOR_AUDIO_GENERATED]" in caplog.text
    assert "[MONITOR_AUDIO_EMITTED]" in caplog.text
    audio_msgs = [m for m in sent_msgs if m.get("type") == "audio"]
    assert len(audio_msgs) == 1
    msg = audio_msgs[0]
    assert msg["mime_type"] == "audio/wav"
    assert msg["codec"] == "pcm_s16le"
    assert msg["sample_rate"] == 8000
    assert msg["conversation_id"] == "ws_2333065959856"
    assert msg["turn_id"] == "turn_3"
    assert msg["message_id"] == "msg_3"
    assert msg["audio"].startswith("UklGR")

