"""Encode the reaim_1 cinema films and write ffprobe.json and manifest.json.

SIMULATION-ONLY OFFLINE RENDERING.

  python finalize.py encode <frames_dir> <out.mp4>
      1920x1080, 25 fps, H.264 (libx264 -preset slow -crf 16), yuv420p,
      BT.709 limited range, from <frames_dir>/%05d.png.
  python finalize.py manifest <out_dir> <trajectory.npz> <timeline.json>
      ffprobe.json for both films and manifest.json (frame count against
      len(ticks) // 2, duration, render time, peak VRAM, render mode, SPP,
      SHA-256 of the trajectory and timeline).
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

FPS = 25


def encode(frames_dir, out):
    frames = sorted(Path(frames_dir).glob("[0-9][0-9][0-9][0-9][0-9].png"))
    assert frames and frames[0].stem == "00000" and int(frames[-1].stem) == len(frames) - 1, "frame sequence has gaps"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-framerate", str(FPS), "-i", str(Path(frames_dir) / "%05d.png"),
           "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p",
           "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(FPS),
           "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    print(json.dumps(dict(out=str(out), frames=len(frames))))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def manifest(out_dir, trajectory, timeline):
    out_dir = Path(out_dir)
    build = out_dir / "build"
    films = {k: out_dir / f"reaim_1_cinema_{k}.mp4" for k in ("clean", "ar_hud")}
    probes = {k: probe(p) for k, p in films.items()}
    (out_dir / "ffprobe.json").write_text(json.dumps({films[k].name: v for k, v in probes.items()}, indent=1))
    ticks = len(np.load(trajectory)["time_s"])
    rows = [json.loads(line) for line in (out_dir / "frames.jsonl").read_text().splitlines()]
    summaries = {k: json.loads((build / "film" / f"render_film_{k}_summary.json").read_text()) for k in ("main", "macro")}
    hud = json.loads((build / "hud" / "hud_render_summary.json").read_text())
    agx = [json.loads(line) for line in (build / "film" / "agx.jsonl").read_text().splitlines()]
    wall = json.loads((build / "film" / "wall.json").read_text())
    videos = {}
    for k, p in probes.items():
        v = next(s for s in p["streams"] if s["codec_type"] == "video")
        videos[films[k].name] = dict(frames=int(v["nb_read_frames"]), width=v["width"], height=v["height"], codec=v["codec_name"],
                                     profile=v.get("profile"), pix_fmt=v["pix_fmt"], r_frame_rate=v["r_frame_rate"],
                                     duration_s=float(p["format"]["duration"]), size_bytes=int(p["format"]["size"]),
                                     encoder="libx264 -preset slow -crf 16")
    expected = ticks // 2
    ok = all(v["frames"] == expected and v["width"] == 1920 and v["height"] == 1080 and v["pix_fmt"] == "yuv420p"
             and v["r_frame_rate"] == "25/1" for v in videos.values())
    mode = summaries["main"]["mode"]
    render_s = summaries["main"]["seconds"] + summaries["macro"]["seconds"]
    m = dict(
        note="simulation-only offline cinema replay of 05_dex_tactile_reaim/reaim_1 (scratch capture run behind "
             "trajectory_50hz.npz; not the run behind hud.mp4/summary.json)",
        frame_check=dict(frames=expected, ticks=ticks, expected_len_ticks_div_2=expected, films_match=ok),
        fps=FPS, stride_ticks=2, duration_s=expected / FPS,
        films=videos,
        render=dict(renderer="ovrtx 0.6.0", rendermode="Real-Time Path-Tracing" if mode == "rtpt" else "PathTracing",
                    stage_mode_key=mode, rtpt_spp_per_step=4, steps_per_frame=summaries["main"]["steps_per_frame"],
                    spp_per_frame=4 * summaries["main"]["steps_per_frame"] if mode == "rtpt" else None, max_bounces=6,
                    dlss_nr=False, dlss_frame_generation=False, denoiser="OptiX (blendFactor 0.15)",
                    depth_of_field=summaries["main"]["dof"], reason_dof_off=(
                        "post-process DoF under Real-Time Path-Tracing leaves ragged halos on in-focus silhouettes against the "
                        "defocused background (f/2.8 and f/8 both; see build/rtpt_dof_probe.png); DoF off is clean"),
                    exposure=rows[0]["main"]["exposure"], ev100=5.4, tone_map="Blender 4.2 OCIO AgX (sRGB display), TPDF dither",
                    main=dict(resolution=[1920, 1080], frames=summaries["main"]["frames"], seconds=summaries["main"]["seconds"],
                              preroll_frames=summaries["main"]["preroll_frames"]),
                    macro=dict(resolution=[640, 360], frames=summaries["macro"]["frames"], seconds=summaries["macro"]["seconds"],
                               preroll_frames=summaries["macro"]["preroll_frames"]),
                    total_render_s=round(render_s, 1), render_plus_tonemap_wall_s=wall["wall_s"],
                    hud_render_s=hud["seconds"],
                    peak_vram_gpu_mib=max(s["peak_vram_gpu_mib"] for s in summaries.values()),
                    peak_vram_process_mib=max(s["peak_vram_process_mib"] for s in summaries.values()),
                    gpu="NVIDIA RTX A4500 20 GB (local)"),
        tonemap_checks=dict(frames=len(agx), nonfinite_pixels=sum(a["nonfinite"] for a in agx),
                            max_clipped_frac=max(a["clipped_frac"] for a in agx)),
        mode_comparison=json.loads((out_dir / "mode_compare.json").read_text()) if (out_dir / "mode_compare.json").exists() else None,
        inputs=dict(trajectory=dict(path=str(trajectory), sha256=sha256(trajectory)),
                    timeline=dict(path=str(timeline), sha256=sha256(timeline)),
                    pip_frames="pip_frames_capture/ (capture-run onboard camera_head frames, same run as the trajectory)"),
        outputs=dict(frames_jsonl="frames.jsonl", clean=films["clean"].name, ar_hud=films["ar_hud"].name,
                     ffprobe="ffprobe.json", mode_compare="mode_compare.png"),
        hardware_readiness=("HUD reads only onboard records: RH56DFTP per-zone normal force, contact flag and CoP; "
                            "BeliefGraph vision / re-observation / observe_contact estimates; task-graph status; onboard "
                            "camera_head frames with on-robot detector boxes. No shear, no friction ratio, no simulator object pose."),
    )
    (out_dir / "manifest.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(dict(films_match=ok, frames=expected, total_render_s=m["render"]["total_render_s"],
                          peak_vram_gpu_mib=m["render"]["peak_vram_gpu_mib"])))


if __name__ == "__main__":
    mode, *rest = sys.argv[1:]
    {"encode": encode, "manifest": manifest}[mode](*rest)
