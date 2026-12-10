from typing import List, Optional
from fastapi import APIRouter

from src.controllers import call_controller
from src.validators.call_validator import CallLogOut

router = APIRouter(prefix="/calls", tags=["Calls"])

router.add_api_route("", call_controller.list_calls, methods=["GET"], response_model=List[CallLogOut])
router.add_api_route("/active", call_controller.get_active_call_for_org, methods=["GET"])
router.add_api_route("/latest", call_controller.get_latest_call, methods=["GET"], response_model=Optional[CallLogOut])
router.add_api_route("", call_controller.create_call, methods=["POST"], response_model=CallLogOut, status_code=201)
router.add_api_route("/{call_id}/note", call_controller.save_call_note, methods=["POST"])
router.add_api_route("/{call_id}/hold", call_controller.toggle_call_hold, methods=["POST"])
router.add_api_route("/{call_id}/mute", call_controller.toggle_call_mute, methods=["POST"])
