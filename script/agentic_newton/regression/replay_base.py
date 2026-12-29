"""Offline controller comparison using recorded subgoals and open-loop clip kinematics only.

No inference, simulator, policy, judge, video, or physical feedback. For each
approach use the recorded XY and assume the robot initially faces the table.
Both methods see the same idealized motion player. There is no depth archive.
"""
import json
import math
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import numpy as np

from fresh_native import Client
from audit_fresh import base_dispatches, lines
from kinex_sim_g1_newton import agent_actions, manipulation, motion


def reference(xy, yaw):
    lib, player, skills, _ = motion.load()
    env = SimpleNamespace(pose=lambda: [*xy, 0., yaw], tactile=lambda: {"opposed_contact": True})
    ctx = skills.Ctx(env, lib.copy(), "open")
    ctx.on_tick = None
    ctx.rotation = 0.
    env.pose = lambda: [*ctx.player.s.xy, 0., ctx.player.s.psi]

    def tick(cmd=None):
        before = ctx.player.s.psi
        ctx.player.step(cmd or player.Command())
        ctx.rotation += abs(ctx.player.s.psi - before)
        ctx.t += 1
        if ctx.on_tick:
            ctx.on_tick()

    ctx.tick = tick
    return ctx


def compare(row, client):
    req, decision = row["request"], row["result"]["decision"]
    obs = req["observation"]
    revision = decision["pad_revision"]
    pads = {p["revision"]: p for p in obs["pad_observations"]}
    xy, face = obs["xy_m"], pads[revision]["face"]
    reference_ctx = reference(xy, face)
    runner = agent_actions.Skills(reference_ctx, SimpleNamespace(sim=SimpleNamespace(steps=0)),
                                 req["instruction"], client)
    runner.tick = lambda: reference_ctx.t
    runner.pads, runner.held = pads, True
    empty = SimpleNamespace(points=np.empty((0, 0, 3)), valid=np.empty((0, 0), dtype=bool), T=np.eye(4))
    runner.sense.frame = lambda: empty
    runner.view = lambda: (None, empty)
    target = runner.stand_off(revision)
    old = reference(xy, face)
    manipulation.walk_to(old, target, face, stop=.15)
    tight = reference(xy, face)
    manipulation.walk_to(tight, target, face, stop=.035)
    intent = client.ask(**req, recorded_decision=decision)
    assert intent["allowed"]
    client.revision = intent["graph_revision"]
    outcome = runner.approach(revision)

    def metrics(ctx):
        return dict(rotation_deg=round(math.degrees(ctx.rotation), 2),
                    end_error_m=round(float(np.linalg.norm(ctx.pose()[:2] - target)), 4),
                    yaw_error_deg=round(math.degrees(abs(math.remainder(ctx.pose()[2] - face, 2 * math.pi))), 2),
                    reference_frames=ctx.t)

    return dict(pad_revision=revision, tick=obs["tick"], original=metrics(old), tight_stop=metrics(tight),
                planned=metrics(reference_ctx), phases=[name for _, name in reference_ctx.phases], outcome=outcome)


if __name__ == "__main__":
    folder, source = map(Path, sys.argv[1:])
    with socket.socket(fileno=3) as sock, sock.makefile("rwb") as channel:
        sock.settimeout(60)
        client = Client(channel, folder)
        rows = [compare(row, client) for row in map(json.loads, source.read_text().splitlines())
                if row["request"]["stage"] == "decide"
                and row["result"]["decision"]["remaining_subgoals"][0] == "approach"
                and not row["request"]["observation"]["walk_in_flight"]]
    assert rows
    dispatched = base_dispatches(lines(folder / "decisions.jsonl"), lines(folder / "motion.jsonl"))
    assert dispatched and all(m["outcome"] in ("reached", "deviated") for m in dispatched)
    report = dict(mode="offline_reference", source=str(source), assumed_yaw="pad face", dispatches=dispatched,
                  obstacles="unavailable", feedback="reference player only", approaches=rows)
    (folder / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
