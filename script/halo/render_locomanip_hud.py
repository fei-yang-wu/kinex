"""Replay ROS sensors, visual beliefs and judge events on the recording clock."""
from bisect import bisect_left
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

from render_hud_video import (BG, BLUE, BOLD, DIM, FF, GOLD, LINE, MINT, PANEL,
                              RED, STATUS, WHITE, assemble, panel, read_lines, tag, text, yaw)

ORANGE, CYAN = "#ffa750", "#53e4ef"
HOLD = 35
ROLES = {"held_out_promote": "Held-out validation", "unseen": "Walking transfer", "chain": "Doorway transfer"}


def header(d, ep, sample, t, verdict):
    d.rectangle((0, 0, 959, 55), PANEL)
    text(d, 16, 17, ep["task"], WHITE, 19, BOLD)
    text(d, 16, 41, f"{ep['role'].replace('held_out_promote', 'held out').upper()}   /   SEED {ep['seed']}", DIM, 13)
    tag(d, 277, 17, 209, "REALTIME 50Hz · NO-PAUSE", MINT)
    text(d, 280, 42, "Phase   " + sample["robot"]["phase"], GOLD, 14)
    wall = max(0., (sample["wall_ms"] - ep["origin_ms"])/1000 + t - sample["sim_t_s"])
    if verdict is not None:
        wall = ep["wall_s"]
    text(d, 524, 17, f"SIM  {t:5.2f} s    WALL  {wall:5.2f} s", WHITE, 15)
    rate = f"{t/wall:.2f}×" if wall > .1 else "—"
    text(d, 524, 42, f"RTF  {rate}      G1  /  29 DOF", DIM, 14)
    label, color = ("RUNNING", GOLD) if verdict is None else (("PASS", MINT) if verdict else ("FAIL", RED))
    tag(d, 830, 28, 111, label, color)
    text(d, 988, 29, "Internal Cognition Inspector", WHITE, 21, BOLD)
    text(d, 1432, 29, "KINEX  /  G1", MINT, 16)


def graph_panel(d, nodes):
    panel(d, 58, 289, "01", "TaskGraph  /  mission DAG")
    if not nodes:
        text(d, 995, 160, "Preparing the task graph", DIM)
        return
    for i, node in enumerate(nodes):
        # Six nodes end at y 244, clear of the invariants line at 271.
        y = 114 + i*(26 if len(nodes) > 4 else 39)
        status = node["status"]
        color = STATUS.get(status, DIM)
        if node["depends_on"]:
            d.line((1005, y-21, 1005, y-10), DIM, 2)
            d.polygon([(1001, y-14), (1009, y-14), (1005, y-9)], DIM)
        d.ellipse((999, y-6, 1011, y+6), color if status == "done" else BG, outline=color, width=2)
        text(d, 1025, y, node["id"], GOLD if status == "running" else WHITE, 16)
        text(d, 1256, y, node.get("habit_id", ""), BLUE, 14)
        tag(d, 1461, y, 105, "ACTIVE" if status == "running" else status.upper(), color)
    text(d, 995, 271, "Invariants    " + "   ·   ".join(nodes[0]["invariants"]), DIM, 14)


def beliefs_panel(d, robot, visual, prior, guard, palette=(ORANGE, CYAN), waiting="box and pad"):
    panel(d, 299, 521, "02", "BeliefGraph  /  onboard RGB-D")
    q = "   ".join(f"{v:+.3f}" for v in robot["cameras"]["camera_head"]["orientation_xyzw"])
    text(d, 995, 351, "Head xyzw    " + q, DIM, 14)
    if visual:
        for i, node in enumerate(visual["belief_graph_summary"]):
            xyz = " ".join(f"{v:.3f}" for v in node["pos_mean"])
            sig = " ".join(f"{1000*math.sqrt(v):.1f}" for v in node["pos_cov_diag"])
            text(d, 995, 376+i*22, f"{node['key']:<11} {xyz} m    σ {sig} mm", palette[i], 15)
        s = visual["perception_stats"]
        trace = f"{s['cov_trace_before']:.2e} → {s['cov_trace_after']:.2e} m²"
        text(d, 995, 425, f"Σ trace   {trace}     {s['frames']} frames", WHITE, 14)
    else:
        text(d, 995, 393, f"Waiting for complete {waiting} silhouettes", DIM, 15)
    if prior:
        text(d, 995, 454, prior["id"] + "  ←  " + prior["source_episodes"][0], BLUE, 14)
    if guard:
        m2, tau2 = guard["m2"], guard["tau2"]
        color = MINT if guard["status"] == "done" else RED
        text(d, 995, 491, f"Guard   m² {m2:.3f}   /   τ² {tau2:.3f}", color, 15)
        d.rounded_rectangle((1330, 486, 1564, 496), 4, LINE)
        d.rectangle((1330, 486, 1330 + int(234*min(m2/tau2, 1)), 496), color)
    else:
        text(d, 995, 491, "Guard    awaiting pre-motion check", DIM, 14)


def runtime_panel(d, habits, calls):
    panel(d, 531, 708, "03", "Habit  /  live calls")
    for i, h in enumerate(habits):
        x = 994 + i*250
        text(d, x, 583, f"{h['id']} v{h['version']}", WHITE, 14)
        tag(d, x + (115 if h["id"] == "halo-door" else 203), 583, 90, h["status"].upper(),
            MINT if h["status"] == "active" else GOLD)
    for i, (t, name) in enumerate(calls[-5:]):
        y = 609 + 20*i
        text(d, 995, y, f"{t:6.2f}s", DIM, 14)
        text(d, 1085, y, name, WHITE if i == min(4, len(calls)-1) else BLUE, 14)


def belief_map(d, sample, visual, palette=(ORANGE, CYAN)):
    """The panel background and the 2D map of visual beliefs and the live G1."""
    pelvis = sample["robot"]["pelvis"]
    d.rectangle((0, 596, 959, 719), PANEL)
    d.rectangle((12, 604, 209, 711), BG, outline=LINE)

    def point(x, y, *_):
        return 24+(x-2.2)*31, 704-(y-1.85)*31

    for x in range(3, 8):
        u, _ = point(x, 0)
        d.line((u, 605, u, 710), LINE)
    if "door" in sample["scene"]["objects"]:
        d.line([point(4.6, 2.85), point(4.6, 4.85)], DIM, 2)
    text(d, 226, 618, "RGB-D  AT  PICK", WHITE, 14, BOLD)
    if visual:
        for i, n in enumerate(visual["belief_graph_summary"]):
            x, y = point(*n["pos_mean"])
            col = palette[i]
            sx, sy = np.sqrt(n["pos_cov_diag"][:2])
            # Magnify uncertainty alone so millimetre deviations are visible.
            a, b = 31*100*sx, 31*100*sy
            d.ellipse((x-a, y-b, x+a, y+b), outline=col, width=2)
            d.ellipse((x-3, y-3, x+3, y+3), fill=col)
            text(d, 226, 644+21*i, f"{n['key']:<11} σ {100*math.hypot(sx,sy):.2f} cm", col, 13)
    text(d, 226, 696, "G1 live  ·  σ rings ×100", MINT, 12)
    x, y = point(*pelvis["position_m"])
    a = yaw(pelvis)
    d.ellipse((x-4, y-4, x+4, y+4), MINT)
    d.polygon([(x+r*math.cos(a+b), y-r*math.sin(a+b)) for r, b in ((16, 0), (6, .65), (6, -.65))], MINT)


def bar_rows(d, bars, top=615, step=22):
    for i, (name, value, scale, unit, col) in enumerate(bars):
        y = top+step*i
        text(d, 442, y, name, DIM, 14)
        d.rounded_rectangle((557, y-4, 828, y+4), 4, LINE)
        width = round(271*min(value/scale, 1))
        if width:
            d.rectangle((557, y-4, 557+width, y+4), col)
        text(d, 841, y, f"{value:7.2f} {unit}", col, 15)


def strip(d, sample, visual):
    belief_map(d, sample, visual)
    robot = sample["robot"]
    # Replay-only measurements. None of this scene stream enters the controller.
    obj = sample["scene"]["objects"]
    box, pad = [obj[k]["position_m"] for k in ("carry_box", "target_pad")]
    err = 100 * math.dist(box[:2], pad[:2])
    c = robot["box_contacts_N"]
    door = max(robot["contacts_N"][k] for k in ("door", "wall"))
    bars = [("L palm", c["left_palm_box_N"], 20, "N", ORANGE),
            ("R palm", c["right_palm_box_N"], 20, "N", ORANGE),
            ("Box Z", box[2], 1.25, "m", BLUE), ("Target err", err, 140, "cm", CYAN),
            ("Door / wall", door, 1, "N", RED if door >= 1 else MINT)]
    bar_rows(d, bars)


@lru_cache(2)
def inset(path):
    with Image.open(path) as im:
        return im.resize((256, 160), Image.Resampling.LANCZOS)


def nearest(rows):
    stamps = [r["sim_t_s"] for r in rows]

    def lookup(t):
        i = bisect_left(stamps, t)
        return min(rows[max(0, i-1):i+1], key=lambda r: abs(r["sim_t_s"] - t))

    return lookup


def composite(ep, times, draw_header=header, draw_strip=strip, palette=(ORANGE, CYAN), waiting="box and pad",
              overlay=None):
    folder = Path(ep["raw_mp4"]).parent.parent
    frames = folder / "pip_frames"
    pip = nearest(read_lines(frames / "manifest.jsonl"))
    sample_at = nearest(read_lines(folder / "telemetry.jsonl"))
    events = read_lines(folder / "events.jsonl")
    calls, visual, guard, verdict, pending = [], None, None, None, None
    i = 0
    command = FF + ["-i", ep["raw_mp4"], "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        # The judge runs at the terminal clock tick, sometimes after the
        # final recording sample. Hold the last RGB for the measured verdict.
        for j, t in enumerate(times + [ep["sim_t_s"]]*HOLD):
            if j < len(times):
                raw = Image.frombytes("RGB", (960, 540), decoder.stdout.read(960*540*3))
            while i < len(events) and events[i]["sim_t_s"] <= t + 1e-6:
                event = events[i]
                result = event["result_summary"]
                name = event["action"]
                if result.get("perception_stats"):
                    visual = result
                    name = "belief.observe   /   3 RGB-D pairs"
                    guard = None
                if result.get("guard"):
                    guard = result["guard"]
                if name == "world.judge" and "judge" in result:
                    verdict = result["judge"]["passed"]
                if event["tool"] != "exec":
                    name = event["tool"] + "." + name
                # A finished call completes its own pending entry instead of repeating it.
                repeat = pending == name and not result.get("pending")
                pending = name if result.get("pending") else None
                if not repeat and name not in ("stage.py", "halo_pick_place.py", "halo_dex_pick_place.py",
                                               "halo_door.py"):
                    calls.append((event["sim_t_s"], name))
                i += 1
            state = events[i-1] if i else {}
            sample = sample_at(t)
            image = Image.new("RGB", (1600, 720), BG)
            image.paste(raw, (0, 56))
            d = ImageDraw.Draw(image)
            draw_header(d, ep, sample, t, verdict)
            d.rounded_rectangle((688, 69, 949, 257), 6, BG, outline=CYAN)
            text(d, 701, 83, "ONBOARD CAMERA_HEAD RGB-D", CYAN, 14)
            frame = pip(t)
            if frame["sim_t_s"] <= t+.12:
                image.paste(inset(frames / frame["file"]), (691, 95))
            else:
                text(d, 730, 175, "Acquiring stream", DIM)
            draw_strip(d, sample, visual)
            graph = state.get("graph", {})
            graph_panel(d, graph["nodes"] if graph.get("task_id") == ep["id"] else [])
            domain = "halo.door" if ep["role"] == "chain" and visual is None else ep["domain"]
            priors = state.get("priors", {}).get("priors", [])
            prior = next((p for p in priors if p["domain"] == domain and p["status"] == "active"), None)
            beliefs_panel(d, sample["robot"], visual, prior, guard, palette, waiting)
            habits = state.get("registry", {}).get("habits", [])
            runtime_panel(d, [h for h in habits if ep["role"] == "chain" or h["id"] == ep["habit_id"]], calls)
            if overlay:
                overlay(d, ep, t, sample, events[:i])
            yield image
        assert verdict is ep["passed"]
        if decoder.stdout.read() or decoder.wait():
            raise RuntimeError("recording frame count mismatch")


def card(ep, index):
    image = Image.new("RGB", (1600, 720), BG)
    d = ImageDraw.Draw(image)
    d.rectangle((140, 211, 147, 496), CYAN)
    text(d, 190, 239, f"KINEX    /    HALO     +     RGB-D                          0{index}   /   03", CYAN, 24)
    text(d, 186, 347, ROLES[ep["role"]], WHITE, 76, BOLD)
    text(d, 193, 456, f"{ep['task']}     ·     {ep['habit_id']}     ·     Seed {ep['seed']}", DIM, 26)
    return image


if __name__ == "__main__":
    assemble(Path(sys.argv[1]).resolve(), count=3, output_name="00_hsah_locomanip_realtime_showcase.mp4",
             draw_card=card, compose=composite, hold=HOLD)
