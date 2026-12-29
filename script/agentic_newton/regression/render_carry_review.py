"""Human review only. Synchronize recorded spectator frames and 50 Hz offline measurements."""
import math
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

from audit_carry import project
from audit_fresh import lines
from campaign import read, require

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render_showcase_videos import _spawn_ffmpeg


def camera(path, first, last):
    """Keep original samples. Never generate intermediate camera views."""
    size = 864 * 486 * 3
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-vf", f"trim=start_frame={first}:end_frame={last+1},scale=864:486",
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    require(len(data) == (last-first+1)*size, "missing camera frames")
    return {i+first: Image.frombytes("RGB", (864, 486), data[i*size:(i+1)*size]) for i in range(last-first+1)}


def render(root, revision):
    result = read(root / "carry.json")
    segment = next(s for s in result["segments"] if s["revision"] == revision)
    require(segment["gait"] in ("left", "right"), "expected a lateral movement")
    start, end = segment["start_tick"], segment["end_tick"]
    measurements = lines(root / "offline_carry.jsonl")
    trace = measurements[start:end+1]
    lo, hi = max(0, start-50), min(len(measurements)-1, end+30)
    archive = root / "fresh_third_person_trace.npz"
    if archive.is_file():
        # The archive includes reset at index 0. Measurement i follows step i+1.
        scripts = Path(__file__).resolve().parents[1]
        native = scripts.parents[2] / "kinex-sim/simulators/g1_newton/native.sh"
        clip = root / f"sidestep-{revision}-clean.mp4"
        subprocess.run([native, scripts / "render_third_person.py", "--trace", archive,
                        "--start", str(lo+1), "--stop", str(hi+2), "--fps", "25", "--out", clip], check=True)
        images = camera(clip, 0, hi-lo)
        every, offset = 1, -lo
    else:
        every, offset = read(root / "fresh_meta.json")["sample_every"], 1
        images = camera(root / "fresh_clean.mp4", (lo+offset)//every, (hi+offset)//every)
    yaw = trace[0]["base"][3]
    series = {k: [100*project(trace[0][k], row[k], yaw)["right_m"] for row in trace] for k in ("base", "cylinder")}
    yaw_changes = [abs(math.degrees(math.remainder(r["base"][3]-yaw, math.tau))) for r in trace]
    require(math.isclose(series["base"][-1], 100*segment["base"]["right_m"]), "incorrect displacement")
    # Fixed scale for the full command, expressed relative to its starting heading.
    low = 5 * math.floor(min(-1, *series["base"], *series["cylinder"]) / 5)
    high = 5 * math.ceil(max(1, *series["base"], *series["cylinder"]) / 5)
    x = lambda i: round(958 + i * 282 / (len(trace)-1))
    y = lambda v: round(375 - (v-low)*182 / (high-low))
    fonts = {(s,b): ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans" +
                                      ("-Bold" if b else "") + ".ttf", s)
             for s in (16, 18, 20, 24, 30, 32) for b in (True, False)}
    ink, dim, cyan, amber = "#f6f8fb", "#b7c1d3", "#65dccc", "#ffbb75"
    proc = _spawn_ffmpeg(root / f"sidestep-{revision}.mp4", 25)
    try:
        for t in range(lo, hi+1):
            i = min(max(t-start, 0), len(trace)-1)
            canvas = Image.new("RGB", (1280, 720), "#101820")
            canvas.paste(images[(t+offset)//every], (24, 90))
            d = ImageDraw.Draw(canvas)

            def label(a, b, content, size=18, fill=ink, bold=False, anchor="lm"):
                d.text((a, b), content, font=fonts[size,bold], fill=fill, anchor=anchor)

            label(24, 29, "G1    /    NEWTON SIMULATION    /    SEED 0", 16, dim, True)
            label(24, 62, f"Carrying the cylinder  ·  {segment['gait'].capitalize()} sidestep", 30, ink, True)
            label(1250, 50, f"Plan {revision}    /    {t/50:.2f} s", 20, dim, False, "rm")
            label(918, 112, "Rightward travel", 24, ink, True)
            label(918, 148, "Relative to initial heading  ·  cm", 16, dim)
            for k in sorted(set([low, 0, high])):
                d.line((958, y(k),1240, y(k)), fill="#435362", width=1)
                label(946,y(k),str(k),16,dim,False,"rm")
            for name, colour, title, top in [("base",cyan,"Pelvis",443), ("cylinder",amber,"Cylinder",487)]:
                points = [(x(j), y(v)) for j,v in enumerate(series[name][:i+1])]
                if len(points)>1:
                    d.line(points, fill=colour, width=3)
                u,v = points[-1]
                d.ellipse((u-5,v-5,u+5,v+5),fill=colour)
                label(918, top, title, 20, colour, True)
                label(1240,top,f"{series[name][i]:.1f} cm",30,colour,True,"rm")
            label(958,400,"0 s",16,dim)
            label(1240,400,f"{(end-start)/50:.2f} s",16,dim,False,"rm")
            label(918,540,"Peak yaw change",18,dim)
            label(1240,540,f"{max(yaw_changes[:i+1]):.1f}°",24,ink,True,"rm")
            d.line((24,596,1250,596),fill="#435362")
            state = "Before step" if t<start else "During step" if t<end else "Step complete"
            label(24,630,state,24,ink,True)
            count = i+1 if t>=start else 0
            for col,field,name in [(382,"carried","Cylinder held off support"),(852,"opposed","Opposed contacts")]:
                total = sum(r[field] for r in trace[:count])
                label(col,630,name,18,dim)
                label(col+256,630,f"{total}/{count}" if count else "—",20,ink,True)
            label(24,682,f"0.5× playback    •    Spectator camera {50/every:g} Hz    •    Pose and contact measurements 50 Hz    •    No camera interpolation",18,dim)
            proc.stdin.write(canvas.tobytes())
        for _ in range(45):
            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        require(proc.wait() == 0, "video encoding failed")


if __name__ == "__main__":
    render(Path(sys.argv[1]), int(sys.argv[2]))
