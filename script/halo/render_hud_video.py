"""Composite native spectator frames with timestamped ROS and Kinex evidence."""
from bisect import bisect_left
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 25
FF = ["/usr/bin/ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
BG, PANEL, LINE = "#09121f", "#101f31", "#283b50"
WHITE, DIM, BLUE = "#f0f6ff", "#9aafc4", "#76b6ff"
MINT, GOLD, RED = "#56e4bc", "#ffc36a", "#ff8084"
COLORS = {"door": GOLD, "box": "#f7a8df", "human": "#c8adff", "chair": BLUE, "table": GOLD, "pelvis": MINT}
STATUS = {"done": MINT, "running": GOLD, "stale": RED, "blocked": RED, "failed": RED}
MONO = "DejaVuSansMono"
BOLD = "DejaVuSans-Bold"


@lru_cache(None)
def font(size, face):
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{face}.ttf", size, layout_engine=ImageFont.Layout.BASIC)


def text(d, x, y, value, color=WHITE, size=15, face=MONO):
    d.text((x, y), str(value), color, font(size, face), anchor="lm")


def tag(d, x, y, w, value, color):
    d.rounded_rectangle((x, y-11, x+w, y+11), 5, fill=color)
    d.text((x+w/2, y), value, BG, font(12, BOLD), anchor="mm")


def yaw(pose):
    x, y, z, w = pose["orientation_xyzw"]
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def point(x, y):
    return (int(19 + (x-2.2)*26), int(712 - (y-.8)*26))


def map_and_bars(d, sample, nodes):
    robot, scene = sample["robot"], sample["scene"]
    d.rectangle((0, 596, 959, 719), fill=PANEL)
    d.rectangle((*point(2.2, 5), *point(7.4, .8)), fill=BG, outline=LINE)
    for x in range(3, 8):
        d.line([point(x, .8), point(x, 5)], fill=LINE)
    for y in range(1, 5):
        d.line([point(2.2, y), point(7.4, y)], fill=LINE)
    if "door" in scene["objects"]:
        for a, b in ((.8, 1.95), (2.85, 5)):
            d.line([point(4.6, a), point(4.6, b)], fill=DIM, width=2)
        angle = math.radians(scene["layout"]["door"]["open_deg"])
        d.line([point(4.6, 1.95), point(4.6+.9*math.sin(angle), 1.95+.9*math.cos(angle))], GOLD, 2)
    text(d, 173, 614, "BELIEF GRAPH", WHITE, 14, BOLD)
    for i, (key, pose) in enumerate({"pelvis": robot["pelvis"], **scene["objects"]}.items()):
        x, y = point(*pose["position_m"][:2])
        color = COLORS[key]
        if key in nodes:
            # A visible minimum ring marks uncertainties smaller than a pixel.
            rx, ry = np.maximum(8, 2*26*np.sqrt(nodes[key]["pos_cov_diag"][:2]))
            d.ellipse((x-rx, y-ry, x+rx, y+ry), outline=color)
        d.ellipse((x-4, y-4, x+4, y+4), fill=color)
        if key == "pelvis":
            a = yaw(pose)
            d.polygon([(x+r*math.cos(a+b), y-r*math.sin(a+b)) for r, b in ((15, 0), (6, .65), (6, -.65))], MINT)
        text(d, 173, 639+20*i, "●  " + ("G1" if key == "pelvis" else key), color, 14)
    text(d, 173, 701, "WORLD  x / y  m", DIM, 12)
    c = robot["contacts_N"]
    z = robot["pelvis"]["position_m"][2]
    bars = [("Door + wall   <1 N", max(c["door"], c["wall"]), 1, "N"),
            ("Table         <1 N", c["table"], 1, "N"),
            ("Seat raw    ≥100 N", c["seat"], 100, "N"),
            ("Box contact", c["box"], 100, "N"), ("Pelvis height", z, 1, "m")]
    for i, (name, value, limit, unit) in enumerate(bars):
        y = 615+i*22
        color = (RED if value >= limit else MINT) if i < 2 else BLUE
        text(d, 327, y, name, DIM, 14)
        d.rounded_rectangle((502, y-4, 828, y+4), 4, LINE)
        length = round(326*min(1, max(0, value/limit)))
        if length:
            d.rectangle((502, y-4, 502+length, y+4), color)
        text(d, 845, y, f"{value:7.2f} {unit}", color, 15)


def panel(d, y, end, number, title):
    d.rounded_rectangle((973, y, 1587, end), 9, PANEL)
    text(d, 992, y+23, number, MINT, 15, MONO)
    text(d, 1026, y+23, title, WHITE, 18, BOLD)


def graph_panel(d, graph):
    panel(d, 58, 277, "01", "TaskGraph  /  mission DAG")
    if not graph:
        text(d, 994, 165, "Waiting for scene fusion and planning", DIM)
        return
    for i, n in enumerate(graph):
        y = 118 + i*35
        status = n["status"]
        color = STATUS.get(status, DIM)
        if n["depends_on"]:
            d.line((1005, y-24, 1005, y-13), DIM, 2)
            d.polygon([(1001, y-17), (1009, y-17), (1005, y-12)], DIM)
        d.ellipse((997, y-8, 1013, y+8), color if status == "done" else BG, outline=color, width=2)
        text(d, 1027, y, n["id"], color if status == "running" else WHITE, 16)
        if n.get("habit_id"):
            text(d, 1291, y, n["habit_id"], BLUE, 14)
        tag(d, 1461, y, 105, "ACTIVE" if status == "running" else status.upper(), color)
    text(d, 994, 256, "Invariants    " + "   ·   ".join(graph[0]["invariants"]), DIM, 14)


def beliefs_panel(d, sample, nodes, priors, guard):
    panel(d, 287, 505, "02", "BeliefGraph  /  cross-scene priors")
    text(d, 994, 335, "KEY         WORLD XYZ  (m)            YAW      COV xx", DIM, 14)
    for i, (key, node) in enumerate(nodes.items()):
        pose = sample["robot"]["pelvis"] if key == "pelvis" else sample["scene"]["objects"][key]
        x, y, z = pose["position_m"]
        row = f"{key:<10} {x:5.2f}  {y:5.2f}  {z:5.2f}     {math.degrees(yaw(pose)):5.0f}°    {node['pos_cov_diag'][0]:.1e}"
        text(d, 994, 358+i*22, row, COLORS[key], 15)
    if not nodes:
        text(d, 994, 380, "Awaiting world-frame observations", DIM)
    if priors:
        p = priors[0]
        text(d, 994, 439, p["id"] + "  ←  " + ", ".join(p["source_episodes"]), BLUE, 15)
    if guard:
        m2, tau2 = guard["m2"], guard["tau2"]
        color = MINT if guard["status"] == "done" else RED
        text(d, 994, 476, f"Guard    m² {m2:.3f}   /   τ² {tau2:.3f}", color, 15)
        d.rounded_rectangle((1337, 471, 1565, 481), 4, LINE)
        d.rectangle((1337, 471, 1337+int(228*min(m2/tau2, 1)), 481), color)
    else:
        text(d, 994, 476, "Guard    awaiting pre-motion check", DIM, 14)


def runtime_panel(d, habits, history, ep):
    panel(d, 515, 708, "03", "Habit  /  runtime calls")
    # The strict sit audit integrates hip support, unlike the live contact bar.
    if ep["hip_top_mean_N"] is not None:
        metric = f"Hip mean  {ep['hip_top_mean_N']:.1f} N"
    elif ep["skill"] == "push":
        metric = f"Box Δ  {ep['metrics'].get('box_moved_m', 0):.3f} m"
    else:
        metric = f"Door  {ep['door_or_wall_contact_max_N']:.2f} N"
    text(d, 1344, 571, "Final  " + metric, DIM, 14)
    if habits:
        h = habits[0]
        color = MINT if h["status"] == "active" else GOLD
        text(d, 995, 571, f"{h['id']}   v{h['version']}", WHITE, 17)
        tag(d, 1205, 571, 112, h["status"].upper(), color)
    for i, event in enumerate(history[-5:]):
        y = 605+i*21
        name = event["action"]
        if event["tool"] != "exec":
            name = event["tool"] + "." + name
        text(d, 995, y, f"{event['sim_t_s']:6.2f}s", DIM, 14)
        text(d, 1082, y, name, WHITE if event is history[-1] else BLUE, 14)


def read_lines(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def timestamps(folder):
    recording = json.loads((folder / "recording.json").read_text())
    view = recording["views"]["third_person"]
    segment, = view["segments"]
    assert recording["state"] == "complete" and segment["fps"] == FPS
    frames = read_lines(folder / "third_person.frames.jsonl")
    times = []
    for frame in frames:
        held = frame["held_frames_before"]
        if held:
            times.extend([times[-1]] * held)
        assert frame["frame_index"] == len(times)
        times.append(frame["stamp_ns"] * 1e-9)
    assert segment["frames"] == len(times)
    return times


def overlays(ep, times):
    folder = Path(ep["raw_mp4"]).parent.parent
    samples = read_lines(folder / "telemetry.jsonl")
    stamps = [s["sim_t_s"] for s in samples]
    events = read_lines(folder / "events.jsonl")
    history, nodes, guard = [], {}, None
    idx = 0
    for t in times:
        j = bisect_left(stamps, min(t, stamps[-1]))
        sample = min(samples[max(0, j-1):j+1], key=lambda s: abs(s["sim_t_s"]-t))
        # A poll may lag a precise ROS response by one sample. Keep causal order.
        while idx < len(events) and events[idx]["sim_t_s"] <= t + 1e-6:
            event = events[idx]
            history.append(event)
            result = event["result_summary"]
            if "belief_graph_summary" in result:
                nodes = {n["key"]: n for n in result["belief_graph_summary"]}
            if result.get("guard"):
                guard = result["guard"]
            idx += 1
        state = history[-1] if history else {}
        graph = state.get("graph", {})
        habits = [h for h in state.get("registry", {}).get("habits", []) if h["id"] == ep["habit_id"]]
        priors = [p for p in state.get("priors", {}).get("priors", [])
                  if p["domain"] == ep["domain"] and p["status"] == "active"]
        wall = max(0., (sample["wall_ms"] - ep["origin_ms"])/1000 + t - sample["sim_t_s"])
        if abs(t - ep["sim_t_s"]) < 1e-6:
            wall = ep["wall_s"]
        rtf = f"{t/wall:.2f}" if wall > .1 else "—"
        image = Image.new("RGB", (1600, 720), BG)
        d = ImageDraw.Draw(image)
        d.rectangle((0, 0, 959, 55), PANEL)
        text(d, 16, 17, ep["task"], WHITE, 20, BOLD)
        role = "CHAIN" if ep["role"] == "chain" else "HELD OUT"
        text(d, 16, 41, f"{role}   /   SEED {ep['seed']}", DIM, 13)
        tag(d, 235, 17, 209, "REALTIME 50Hz · NO-PAUSE", MINT)
        phase = sample["robot"]["phase"]
        text(d, 236, 42, "Phase   " + phase, GOLD, 14 if len(phase) < 23 else 12)
        text(d, 501, 17, f"SIM  {t:5.2f} s    WALL  {wall:5.2f} s", WHITE, 15)
        text(d, 501, 42, "RTF  " + rtf + "×", DIM, 14)
        text(d, 660, 42, "G1    /    29 DOF", DIM, 13)
        tag(d, 830, 28, 111, "FINAL PASS" if ep["passed"] else "FINAL FAIL", MINT if ep["passed"] else RED)
        text(d, 988, 29, "Internal Cognition Inspector", WHITE, 21, BOLD)
        text(d, 1432, 29, "KINEX  /  G1", MINT, 16)
        map_and_bars(d, sample, nodes)
        graph_panel(d, graph["nodes"] if graph.get("task_id") == ep["id"] else [])
        beliefs_panel(d, sample, nodes, priors, guard)
        runtime_panel(d, habits, history, ep)
        yield image


def encode(path, frames):
    command = FF + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1600x720", "-r", str(FPS), "-i", "-",
                    "-c:v", "libx264", "-threads", "6", "-preset", "veryfast", "-crf", "17",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in frames:
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f"ffmpeg failed encoding {path}")


def composite(ep, times):
    command = FF + ["-i", ep["raw_mp4"], "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        for image in overlays(ep, times):
            pixels = decoder.stdout.read(960*540*3)
            image.paste(Image.frombytes("RGB", (960, 540), pixels), (0, 56))
            yield image
        if decoder.stdout.read() or decoder.wait():
            raise RuntimeError("raw frame count disagrees with recording")


def card(ep, index):
    image = Image.new("RGB", (1600, 720), BG)
    d = ImageDraw.Draw(image)
    d.rectangle((145, 231, 151, 483), fill=MINT)
    text(d, 192, 259, f"KINEX    /    HALO                                      {index:02d}   /   05", MINT, 25)
    text(d, 189, 358, ep["task"], WHITE, 72, BOLD)
    label = "Active habit transfer" if ep["role"] == "chain" else "Held-out validation"
    text(d, 194, 459, f"{label}     ·     {ep['habit_id']}     ·     Seed {ep['seed']}", DIM, 27)
    return image


def verify(path, size, count):
    cmd = ["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
           "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames,duration",
           "-of", "json", str(path)]
    stream, = json.loads(subprocess.check_output(cmd))["streams"]
    assert stream["codec_name"] == "h264" and (stream["width"], stream["height"]) == size
    assert stream["r_frame_rate"] == "25/1" and int(stream["nb_read_frames"]) == count > 0
    assert abs(float(stream["duration"]) - count/FPS) < .01
    if size == (1600, 720):
        assert stream["pix_fmt"] == "yuv420p"
    print(path, count, "frames", stream["duration"], "s", flush=True)
    return stream


def assemble(root, *, count, output_name, draw_card=card, compose=composite, hold=0):
    episodes = json.loads((root / "summary.json").read_text())["episodes"]
    report, selected = {}, []
    for ep in episodes:
        raw = Path(ep["raw_mp4"])
        times = timestamps(raw.parent)
        report[str(raw)] = verify(raw, (960, 540), len(times))
        if ep["hud_mp4"]:
            selected.append((ep, times))
    assert len(selected) == count
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        parts, total = [], 0
        for index, (ep, times) in enumerate(selected, 1):
            if index > 1:
                title = Path(tmp) / f"{index}.mp4"
                # Alternate 38/37 frames for an average 1.5 seconds per cut.
                n = 38 if index % 2 == 0 else 37
                encode(title, [draw_card(ep, index)] * n)
                parts.append(title)
                total += n
            hud = ep["hud_mp4"]
            encode(hud, compose(ep, times))
            report[hud] = verify(hud, (1600, 720), len(times) + hold)
            parts.append(hud)
            total += len(times) + hold
        playlist = Path(tmp) / "playlist.txt"
        playlist.write_text("".join("file '" + str(p).replace("'", "'\\\\''") + "'\n" for p in parts))
        output = root / output_name
        subprocess.run(FF + ["-f", "concat", "-safe", "0", "-i", str(playlist), "-c", "copy",
                             "-movflags", "+faststart", str(output)], check=True)
        report[str(output)] = verify(output, (1600, 720), total)
    (root / "ffprobe.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    assemble(Path(sys.argv[1]).resolve(), count=5, output_name="00_hsah_kinex_realtime_showcase.mp4")
