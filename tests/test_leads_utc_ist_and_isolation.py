from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.config.database import Base
from src.models.appointment import Appointment, AppointmentStatus
from src.models.call_log import CallLog, CallType
from src.models.lead import Lead
from src.models.organization import Organization
from src.services.lead_service import LeadService


def _format_lead_ist(utc_iso: str) -> str:
    dt = datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
    ist = dt.astimezone(ZoneInfo("Asia/Kolkata"))
    hour_12 = ist.strftime("%I").lstrip("0") or "12"
    return f"{ist.strftime('%b')} {ist.day}, {ist.year}, {hour_12}:{ist.strftime('%M %p')}"


def test_leads_utc_serialization_call_start_precedence_and_isolation(tmp_path):
    """
    Verify:
    - Naive UTC DB call_time / answered_at serializes with trailing 'Z' and converts to Dec 12, 2026, 11:51 AM IST.
    - Linked CallLog.answered_at takes precedence over Lead.created_at.
    - Midnight UTC crossing converts accurately (2026-12-11T18:45:00Z -> Dec 12, 2026, 12:15 AM).
    - Missing name/email/service returns 'Not provided', never fabricated values.
    - Metrics, search/filters/sorting, and multi-tenant isolation work strictly per organization.
    """
    engine = create_engine(f"sqlite:///{tmp_path / 'leads_test.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        db.add_all([Organization(id=1, name="Aminoid AI"), Organization(id=2, name="Sarans Hospitals")])
        db.commit()

        c1 = CallLog(
            id=11, organization_id=1, caller_phone="9876543210", call_type=CallType.INBOUND,
            status="completed", duration="03:10",
            answered_at=datetime(2026, 12, 12, 6, 21, 19),
            created_at=datetime(2026, 12, 12, 6, 21, 15),
        )
        c2 = CallLog(
            id=12, organization_id=1, caller_phone="9123456780", call_type=CallType.OUTBOUND,
            status="completed", duration="01:45",
            answered_at=datetime(2026, 12, 11, 18, 45, 0),
            created_at=datetime(2026, 12, 11, 18, 44, 50),
        )
        c3 = CallLog(
            id=21, organization_id=2, caller_phone="9998887776", call_type=CallType.INBOUND,
            status="completed", duration="02:00",
            answered_at=datetime(2026, 12, 12, 5, 0, 0),
            created_at=datetime(2026, 12, 12, 5, 0, 0),
        )
        db.add_all([c1, c2, c3])
        db.commit()

        appt1 = Appointment(
            id=101, organization_id=1, customer="Sanjay", phone="9876543210",
            department="Software", staff="Demo Team", service="AI Voice Agent",
            appointment_date="2026-12-14", appointment_time="11:00 AM", status=AppointmentStatus.CONFIRMED,
        )
        db.add(appt1)
        db.commit()

        l1 = Lead(
            id=1, organization_id=1, lead_number="LEAD-0001", name="Sanjay", phone="9876543210",
            email="sanjay@example.com", call_type="Inbound", call_time=datetime(2026, 12, 12, 9, 0, 0),
            call_log_id=11, appointment_id=101, lead_status="Qualified", appointment_status="Confirmed",
            service_booked="AI Voice Agent", product_service="AI Voice Agent", follow_up_required=True,
            created_at=datetime(2026, 12, 12, 9, 0, 0),
        )
        l2 = Lead(
            id=2, organization_id=1, lead_number="LEAD-0002", name=None, phone="9123456780",
            email=None, call_type="Outbound", call_time=datetime(2026, 12, 11, 18, 45, 0),
            call_log_id=12, appointment_id=None, lead_status="New", appointment_status="Not Booked",
            product_service=None, service_discussed=None,
            created_at=datetime(2026, 12, 11, 19, 0, 0),
        )
        l3 = Lead(
            id=3, organization_id=2, lead_number="LEAD-0003", name="Tenant Two Lead", phone="9998887776",
            email="t2@sarans.com", call_type="Inbound", call_time=datetime(2026, 12, 12, 5, 0, 0),
            call_log_id=21, lead_status="Contacted", appointment_status="Not Booked",
            product_service="Cardiology",
        )
        db.add_all([l1, l2, l3])
        db.commit()

        svc = LeadService(db)
        m1 = svc.get_metrics(1)
        assert m1 == {
            "totalLeads": 2,
            "newLeads": 1,
            "contactedLeads": 0,
            "qualifiedLeads": 1,
            "appointmentsBooked": 1,
            "followUpRequired": 1,
        }

        res1 = svc.get_leads(organization_id=1, sort_by="call_time", sort_order="desc")
        assert res1["total"] == 2
        assert all(r["id"] in (1, 2) for r in res1["results"])
        by_id = {r["id"]: r for r in res1["results"]}

        # Prefer CallLog.answered_at (06:21:19Z) over Lead.created_at (09:00:00Z)
        assert by_id[1]["call_time"] == "2026-12-12T06:21:19Z"
        assert _format_lead_ist(by_id[1]["call_time"]) == "Dec 12, 2026, 11:51 AM"
        assert by_id[1]["product_service"] == "AI Voice Agent"
        assert by_id[1]["appointment_date_time"] == "2026-12-14 at 11:00 AM"

        # Midnight UTC crossing & missing customer/service fields
        assert by_id[2]["call_time"] == "2026-12-11T18:45:00Z"
        assert _format_lead_ist(by_id[2]["call_time"]) == "Dec 12, 2026, 12:15 AM"
        assert by_id[2]["customer"] == "Not provided"
        assert by_id[2]["email"] == "Not provided"
        assert by_id[2]["product_service"] == "Not provided"

        # Search filter & Tenant 2 isolation
        res1_search = svc.get_leads(organization_id=1, search="Sanjay")
        assert res1_search["total"] == 1 and res1_search["results"][0]["id"] == 1

        res2 = svc.get_leads(organization_id=2)
        assert res2["total"] == 1 and res2["results"][0]["customer"] == "Tenant Two Lead"
    finally:
        db.close()
