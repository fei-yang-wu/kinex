"""Five-finger HUDs: the locomanip replay with Inspire RH56DFTP tactile zones.

1600x720, 25 fps, H.264 yuv420p. The zone bars and reflex badges replay the
robot's own tactile stream (`robot_state.tactile`: per-zone normal force and
the reflex state). Scene poses in the telemetry are replay-only measurements
(object height, target error), drawn under "sim eval"; the controller never
read them.
"""
from functools import lru_cache, partial
import math
from pathlib import Path
import sys

from PIL import Image, ImageDraw

from render_hud_video import (BG, BOLD, DIM, GOLD, LINE, MINT, PANEL, RED, WHITE, assemble, read_lines,
                              tag, text)
from render_locomanip_hud import CYAN, HOLD, belief_map, composite

CORAL = "#ff6a5c"
PALETTE = (CORAL, CYAN)
BADGE = "REALTIME 50Hz · INSPIRE RH56 · RGB-D"
ROLES = {"held_out_promote": "Held-out block grasp", "unseen": "Walking five-finger carry",
         "chain": "Doorway five-finger transfer", "reaim": "Tactile miss and re-aim"}
ZONES = ("thumb", "index", "middle", "ring", "pinky", "palm")
FULL = 30.  # N per bar. Mesh contact sums count each contact point.
COUNT = 4


def header(d, ep, sample, t, verdict):
    d.rectangle((0, 0, 959, 55), PANEL)
    text(d, 16, 17, ep["task"], WHITE, 18, BOLD)
    role = ep["role"].replace("held_out_promote", "held out").upper()
    text(d, 16, 41, f"{role}   /   SEED {ep['seed']}", DIM, 13)
    tag(d, 300, 17, 290, BADGE, MINT)
    phase = sample["robot"]["phase"]
    text(d, 302, 42, "Phase   " + phase, GOLD, 14 if len(phase) < 26 else 12)
    wall = max(0., (sample["wall_ms"] - ep["origin_ms"])/1000 + t - sample["sim_t_s"])
    if verdict is not None:
        wall = ep["wall_s"]
    text(d, 610, 17, f"SIM {t:6.2f} s   WALL {wall:6.2f} s", WHITE, 14)
    rate = f"{t/wall:.2f}×" if wall > .1 else "—"
    text(d, 610, 42, f"RTF {rate}   G1 29 + 2×12 DOF", DIM, 13)
    label, color = ("RUNNING", GOLD) if verdict is None else (("PASS", MINT) if verdict else ("FAIL", RED))
    tag(d, 840, 28, 104, label, color)
    text(d, 988, 29, "Internal Cognition Inspector", WHITE, 21, BOLD)
    text(d, 1432, 29, "KINEX  /  G1", MINT, 16)


def strip(d, sample, visual):
    belief_map(d, sample, visual, PALETTE)
    tactile = sample["robot"]["tactile"]
    text(d, 440, 607, "RH56DFTP  normal force", WHITE, 12, BOLD)
    for i, zone in enumerate(ZONES):
        y = 625 + 16*i
        value = tactile["zones"][zone]["normal_N"]
        col = (GOLD if zone == "palm" else CORAL) if tactile["zones"][zone]["active"] else DIM
        text(d, 440, y, zone.capitalize(), DIM, 13)
        d.rounded_rectangle((505, y-4, 690, y+4), 4, LINE)
        width = round(185*min(value/FULL, 1))
        if width:
            d.rectangle((505, y-4, 505+width, y+4), col)
        text(d, 698, y, f"{value:5.1f} N", col, 13)
    # Replay-only: the simulator's object pose, never a controller input.
    objects = sample["scene"]["objects"]
    obj, pad = objects["dex_object"]["position_m"], objects["target_pad"]["position_m"]
    text(d, 790, 690, f"sim eval  obj z {obj[2]:.3f} m", DIM, 12)
    text(d, 790, 707, f"target err {100*math.dist(obj[:2], pad[:2]):5.1f} cm", DIM, 12)


@lru_cache(8)
def reflex_times(folder):
    """First sim time of each reflex event in the robot's tactile stream."""
    first = {}
    for row in read_lines(Path(folder) / "telemetry.jsonl"):
        reflex = row["robot"]["tactile"]["reflex"]
        first.setdefault(reflex["last_event"], row["sim_t_s"])
        if reflex["slip_arrests"]:
            first.setdefault("SLIP_ARRESTED", row["sim_t_s"])
    return first


def overlay(d, ep, t, sample, seen):
    first = reflex_times(str(Path(ep["raw_mp4"]).parent.parent))
    names = {e["action"] for e in seen}
    reaimed = "tactile.TACTILE_REAIM" in names
    missed = "tactile.GRASP_INSUFFICIENT_CONTACTS" in names or first.get("GRASP_INSUFFICIENT_CONTACTS", 1e9) <= t
    contact = next((e["result_summary"]["contact"] for e in reversed(seen)
                    if e["result_summary"].get("contact")), None)
    confirmed = contact is not None or first.get("GRASP_CONFIRMED", 1e9) <= t
    arrests = sample["robot"]["tactile"]["reflex"]["slip_arrests"]
    middle = "TACTILE_REAIM" if reaimed or not missed else "INSUFFICIENT CONTACTS"
    badges = [("GRASP_CONFIRMED", MINT if confirmed else None),
              (middle, GOLD if reaimed else RED if missed else None),
              ("SLIP_ARRESTED" + (f" ×{arrests}" if arrests > 1 else ""), CORAL if arrests else None)]
    for i, (label, color) in enumerate(badges):
        y = 618 + 22*i
        if color:
            tag(d, 790, y, 160, label, color)
        else:
            d.rounded_rectangle((790, y-11, 950, y+11), 5, outline=LINE)
            d.text((870, y), label, DIM, anchor="mm")
    # BeliefGraph: the contact fusion beside the visual trace.
    d.rectangle((990, 462, 1580, 480), PANEL)
    if contact:
        a, b = contact["cov_trace_after_vision"], contact["cov_trace_after_tactile"]
        text(d, 995, 471, f"Tactile  contact_confirmed   Σ vis {a:.2e} → tac {b:.2e} m²", MINT, 13)
    elif missed:
        text(d, 995, 471, "Tactile  GRASP_INSUFFICIENT_CONTACTS  →  re-observe, re-aim", RED, 13)
    else:
        text(d, 995, 471, "Tactile  awaiting a confirmed grasp", DIM, 13)


def card(ep, index):
    image = Image.new("RGB", (1600, 720), BG)
    d = ImageDraw.Draw(image)
    d.rectangle((140, 211, 147, 496), CORAL)
    text(d, 190, 239, f"KINEX   /   HALO   +   INSPIRE RH56   +   RGB-D                0{index}   /   0{COUNT}",
         CORAL, 24)
    text(d, 186, 347, ROLES[ep["role"]], WHITE, 70, BOLD)
    shape = ep.get("obj_shape", "object")
    text(d, 193, 456, f"{ep['task']}   ·   {ep['habit_id']}   ·   {shape}   ·   Seed {ep['seed']}", DIM, 24)
    return image


if __name__ == "__main__":
    assemble(Path(sys.argv[1]).resolve(), count=COUNT, output_name="00_hsah_dex_realtime_showcase.mp4",
             draw_card=card, hold=HOLD, compose=partial(composite, draw_header=header, draw_strip=strip,
                                                        palette=PALETTE, waiting="object and pad",
                                                        overlay=overlay))
