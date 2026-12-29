"""Native evaluation entry. The private socket carries only the approach proposal and FK."""
import json
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render_showcase_videos import run_recording


class Guard:
    def __init__(self, channel):
        self.channel = channel
        self.pending = None

    def ask(self, **data):
        self.channel.write((json.dumps(data, allow_nan=False) + "\n").encode())
        self.channel.flush()
        response = self.channel.readline()
        if not response:
            raise RuntimeError("Kinex disconnected")
        return json.loads(response)

    def reserve(self, start, goal, measured, surface_z):
        self.pending = self.ask(stage="reserve", start=start.tolist(), goal=goal.tolist(),
                                measured=measured.tolist(), surface_z=float(surface_z), stamp_s=time.time())
        return self.pending["allowed"]

    def observe(self, point):
        return self.ask(stage="observe", measured=point.tolist(),
                        plan_revision=self.pending["plan_revision"],
                        graph_revision=self.pending["graph_revision"])["allowed"]


if __name__ == "__main__":
    with socket.socket(fileno=3) as sock, sock.makefile("rwb") as channel:
        sock.settimeout(60)
        request = json.loads((Path(sys.argv[1]) / "request.json").read_text())
        options = SimpleNamespace(out_dir=sys.argv[1], **request["options"])
        run_recording(options, grasp_guard=Guard(channel))
