import asyncio
import os
import sys

backend_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_root not in sys.path:
    sys.path.insert(0, backend_root)

from src.services.deepgram_stt_service import DeepgramStreamingSession

def test_debug_run():
    async def _run():
        print("T1", flush=True)
        final_dispatched = []
        def handle_final(utt_id, text, metrics):
            print("HANDLE_FINAL:", utt_id, text, flush=True)
            final_dispatched.append((utt_id, text))
        session = DeepgramStreamingSession(
            call_id="test_call_yeah_seq",
            on_final=handle_final,
            sample_rate=8000
        )
        session._running = True
        print("T2", flush=True)
        await session._handle_results_message({
            "channel": {"alternatives": [{"transcript": "Yeah. What are the products you have.", "confidence": 0.95}]},
            "is_final": True,
            "speech_final": True,
            "duration": 2.1
        })
        print("T3", flush=True)
        await session._handle_results_message({
            "channel": {"alternatives": [{"transcript": "Yeah", "confidence": 0.92}]},
            "is_final": False,
            "speech_final": False,
            "duration": 0.3
        })
        print("T4", flush=True)
        await session._handle_results_message({
            "channel": {"alternatives": [{"transcript": "Yeah. Please tell me about AI agent.", "confidence": 0.96}]},
            "is_final": True,
            "speech_final": True,
            "duration": 1.8
        })
        print("T5", flush=True)
        if session._debounce_task and not session._debounce_task.done():
            session._debounce_task.cancel()
        print("T6", flush=True)
    print("STARTING ASYNCIO RUN", flush=True)
    asyncio.run(_run())
    print("ASYNCIO RUN FINISHED", flush=True)
