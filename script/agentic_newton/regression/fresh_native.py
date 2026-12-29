"""Transport for the isolated model pilot. No evaluator input crosses the channel."""
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

from native import Guard, run_recording


class Client(Guard):
    def __init__(self, channel, folder, inference=None, semantic=False):
        self.inference = Guard(inference) if inference is not None else None
        super().__init__(channel)
        self.revision = None
        self.trace = folder / "motion.jsonl"
        self.onboard = folder / ".kinex/onboard" if semantic else None
        if self.onboard:
            self.onboard.mkdir()

    def log(self, event, **fields):
        with self.trace.open("a") as f:
            f.write(json.dumps(dict(event=event, **fields), allow_nan=False) + "\n")

    def reserve(self, start, goal, measured, surface_z):
        self.pending = self.ask(stage="reserve", start=start.tolist(), goal=goal.tolist(),
                                measured=measured.tolist(), surface_z=float(surface_z),
                                graph_revision=self.revision)
        return self.pending["allowed"]

    def observe(self, point):
        return self.ask(stage="observe", measured=point.tolist(),
                        plan_revision=self.pending["plan"]["revision"],
                        graph_revision=self.revision)["allowed"]


if __name__ == "__main__":
    with (socket.socket(fileno=3) as sock, sock.makefile("rwb") as channel,
          socket.socket(fileno=4) as bg, bg.makefile("rwb") as inference):
        bg.settimeout(90)
        sock.settimeout(90)
        folder = Path(sys.argv[1])
        semantic = sys.argv[2:3] == ["--sam3"]
        task = sys.argv[3] if semantic else "g1_newton/async-moving-target"
        # Preserve the moving-pad overview's 3x playback. The complete 50 Hz
        # archive drives the real-time and half-speed movement reviews.
        options = SimpleNamespace(robot="g1", task=task, seed=0, name="fresh",
                                  out_dir=folder, sample_every=6, fps=25, rtpt_steps=1, max_steps=12000)
        run_recording(options, agent=Client(channel, folder, inference, semantic))
