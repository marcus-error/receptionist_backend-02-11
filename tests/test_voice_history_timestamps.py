from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from src.models.call_log import CallLog, CallType
from src.validators.call_validator import CallLogOut


def _to_ist_display(utc_iso: str) -> str:
    dt = datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
    ist = dt.astimezone(ZoneInfo("Asia/Kolkata"))
    return ist.strftime("%d %b %Y, %I:%M:%S %p IST")


def test_call_log_out_serializes_naive_and_aware_utc_to_z():
    """
    Known UTC timestamp 2026-12-12T06:21:19Z (whether stored naive in SQLite/MySQL or tz-aware)
    must serialize as 2026-12-12T06:21:19Z and convert to 12 Dec 2026, 11:51:19 AM IST.
    """
    naive_call = CallLog(
        id=1,
        organization_id=1,
        caller_phone="9876543210",
        call_type=CallType.INBOUND,
        status="completed",
        duration="04:14",
        recording_url="/recordings/call_1.wav",
        answered_at=datetime(2026, 12, 12, 6, 21, 19),
        ended_at=datetime(2026, 12, 12, 6, 25, 33),
        created_at=datetime(2026, 12, 12, 6, 21, 10),
        updated_at=datetime(2026, 12, 12, 7, 0, 0),
    )
    out = CallLogOut.model_validate(naive_call).model_dump(mode="json")
    assert out["answered_at"] == "2026-12-12T06:21:19Z"
    assert out["ended_at"] == "2026-12-12T06:25:33Z"
    assert _to_ist_display(out["answered_at"]) == "12 Dec 2026, 11:51:19 AM IST"
    assert _to_ist_display(out["ended_at"]) == "12 Dec 2026, 11:55:33 AM IST"
    assert out["recording_url"] == "/recordings/call_1.wav"


def test_outbound_midnight_utc_crossing_and_milliseconds():
    """
    Outbound call crossing midnight UTC and carrying milliseconds:
    2026-12-11T18:45:00.450Z -> 12 Dec 2026, 12:15:00 AM IST.
    Missing ended_at / answered_at stays None without fabricating timestamps.
    """
    ist_plus = ZoneInfo("Asia/Kolkata")
    aware_start = datetime(2026, 12, 11, 18, 45, 0, 450000, tzinfo=timezone.utc)
    aware_end = datetime(2026, 12, 11, 18, 50, 15, tzinfo=timezone.utc)
    call_out = CallLog(
        id=2,
        organization_id=2,
        caller_phone="9123456780",
        call_type=CallType.OUTBOUND,
        status="completed",
        duration="05:15",
        answered_at=aware_start.astimezone(ist_plus),
        ended_at=aware_end,
        created_at=aware_start,
    )
    dumped = CallLogOut.model_validate(call_out).model_dump(mode="json")
    assert dumped["answered_at"].startswith("2026-12-11T18:45:00.450000Z")
    assert _to_ist_display(dumped["answered_at"]) == "12 Dec 2026, 12:15:00 AM IST"
    assert _to_ist_display(dumped["ended_at"]) == "12 Dec 2026, 12:20:15 AM IST"

    missing_ts = CallLog(
        id=3,
        organization_id=2,
        caller_phone="9123456780",
        call_type=CallType.INBOUND,
        status="missed",
        answered_at=None,
        ended_at=None,
        created_at=None,
    )
    dumped_missing = CallLogOut.model_validate(missing_ts).model_dump(mode="json")
    assert dumped_missing["answered_at"] is None
    assert dumped_missing["ended_at"] is None
    assert dumped_missing["created_at"] is None
