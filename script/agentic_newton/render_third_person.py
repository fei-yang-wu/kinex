#!/usr/bin/env python3
"""Render a zero-switch third-person OVRTX RTPT + AgX .mp4 from a buffered xform trace (.npz).

Runs inside simulators/g1_newton/native.sh AFTER kinex-sim stop frees the GPU:
opens stage.usdc once, renders recorded world states to MP4, and optionally
composites the onboard VLM/HUD inset for human review.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def _ensure_paths() -> None:
    root = Path(__file__).resolve().parents[3]
    kinex_sim = root / "kinex-sim"
    for p in (kinex_sim / "src", kinex_sim / "simulators" / "g1_newton"):
        if str(p) not in sys.path:
            sys.path.append(str(p))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=25, help="Playback frames per second")
    ap.add_argument("--every", type=int, default=1, help="Stride within the archived transforms")
    ap.add_argument("--start", type=int, default=0, help="First frame index in the trace")
    ap.add_argument("--stop", type=int, help="Exclusive last frame index in the trace")
    ap.add_argument("--hud", type=Path, default=None)
    ap.add_argument("--pip-out", type=Path, default=None)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args(argv)
    if min(args.every, args.fps) < 1 or args.start < 0:
        ap.error("expected a positive fps and stride and a nonnegative start")

    os.environ.setdefault("OVRTX_SKIP_USD_CHECK", "1")
    _ensure_paths()
    from kinex_sim_g1_newton import render  # noqa: E402

    selection = slice(args.start, args.stop, args.every)
    with np.load(args.trace, allow_pickle=False) as data:
        xforms = data["xforms"][selection]
        times = data["times_s"][selection]
        stage_dir = str(data["stage_dir"].item())
        paths = data["paths"].tolist() if "paths" in data else None
    n_frames = len(xforms)
    if n_frames == 0:
        raise RuntimeError(f"Empty xform trace: {args.trace}")

    # Both products use a 50-degree lens. At 720p render the main camera
    # pose on the native-size product instead of tracing 1080p then resizing.
    product = "spectator_aux" if (args.width, args.height) == render.RESOLUTION["spectator_aux"] else "spectator_main"
    src_w, src_h = render.RESOLUTION[product]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "/usr/bin/ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{src_w}x{src_h}",
        "-r",
        str(args.fps),
        "-i",
        "-",
        "-vf",
        f"scale={args.width}:{args.height}:flags=lanczos",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.out),
    ]
    renderer = render.Renderer(Path(stage_dir))
    t0 = time.time()
    try:
        if paths is not None and paths != renderer.paths:
            raise ValueError("trace and stage paths differ")
        if product != "spectator_main":
            dst = renderer.paths.index(renderer.cameras[product])
            src = renderer.paths.index(renderer.cameras["spectator_main"])
            xforms[:, dst] = xforms[:, src]
        with subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE) as proc:
            for idx, pose in enumerate(xforms):
                dt = float(times[idx] - times[idx-1]) if idx else 1 / args.fps
                renderer.xform.write(np.ascontiguousarray(pose, dtype=np.float64))
                out = renderer.render(product, 5 if idx == 0 else 1, delta_time=dt)
                rgb = render.agx_display(out["HdrColor"])
                proc.stdin.write(rgb.tobytes())
                if (idx + 1) % 100 == 0:
                    print(f"[third_person] {idx+1}/{n_frames} frames", flush=True)
        if proc.returncode:
            raise RuntimeError(f"ffmpeg failed with exit code {proc.returncode}")
    finally:
        renderer.close()

    elapsed = time.time() - t0
    print(f"[third_person] rendered {n_frames} frames -> {args.out} ({elapsed:.1f}s)", flush=True)

    if args.hud and args.pip_out and args.hud.is_file():
        args.pip_out.parent.mkdir(parents=True, exist_ok=True)
        # Scale HUD video onto bottom-right corner and time-stretch HUD to match third-person duration cleanly.
        dur_tp = float(
            subprocess.check_output(
                ["/usr/bin/ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(args.out)],
                text=True,
            ).strip()
        )
        dur_hud = float(
            subprocess.check_output(
                ["/usr/bin/ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(args.hud)],
                text=True,
            ).strip()
        )
        pts_ratio = dur_tp / max(dur_hud, 1e-3)
        pip_cmd = [
            "/usr/bin/ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(args.out),
            "-i",
            str(args.hud),
            "-filter_complex",
            f"[1:v]setpts={pts_ratio:.6f}*PTS,scale=352:-2,drawbox=x=0:y=0:w=iw:h=ih:color=white@0.85:t=2[pip];"
            f"[0:v][pip]overlay=W-w-18:H-h-18:shortest=1[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(args.pip_out),
        ]
        subprocess.run(pip_cmd, check=True)
        print(f"[third_person] composited PiP -> {args.pip_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
