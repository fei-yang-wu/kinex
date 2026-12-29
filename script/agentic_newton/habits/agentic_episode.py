"""Kinex exec entry of the agentic_newton habit: one episode on the live robot graph.

Run by exec inside a Kinex workspace whose Python provider is ROS Jazzy (rclpy,
custom_interfaces). args(): task (kinex-sim task id), seed, mode (sync |
kinex-async), grounder (offline | vlm), instruction. The executive reads only
onboard signals; the result is the executive's report (no judge).
"""
import asyncio
import os
import sys
from pathlib import Path

SCRIPT = Path(os.environ.get("AGENTIC_NEWTON_DIR", Path(__file__).resolve().parents[3] / "script/agentic_newton"))
sys.path.insert(0, str(SCRIPT))

from kinex import args, finish                     # noqa: E402

from grounding import make_grounder                 # noqa: E402
from habits.backends import RosBackend              # noqa: E402
from habits.executive import ExecConfig, Executive  # noqa: E402


async def main(request):
    backend = RosBackend(request["task"], int(request.get("seed", 0)), instruction=request.get("instruction"))
    await backend.start()
    try:
        config = ExecConfig(mode=request.get("mode", "kinex-async"),
                            search_offset_rad=request.get("search_offset_rad"))
        executive = Executive(backend, make_grounder(request.get("grounder", "offline"), backend.clock), config)
        return await executive.run(request["task"])
    finally:
        await backend.close()


finish(asyncio.run(main(dict(args()))))
