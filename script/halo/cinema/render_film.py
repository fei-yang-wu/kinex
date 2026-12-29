"""Render the film frames of frames.jsonl with ovrtx (main + macro cutaway).

SIMULATION-ONLY OFFLINE RENDERING. Poses every robot link and prop from the
recorded trajectory tick of each film frame, writes the film cameras' pose,
focal length and focus from frames.jsonl, and renders:

  film_main_<mode>   1920x1080 HdrColor + DistanceToImagePlaneSD depth
  film_macro_<mode>  640x360, only on frames whose macro camera is active

HdrColor is staged as `<out>/staging/<name>.npz` (keys hdr, dst) for
`agx.py watch`, which writes the AgX PNG and deletes the npz once verified.
Depth is kept as a 16-bit PNG in millimetres (0 = no surface).

  python render_film.py <trajectory.npz> <build_dir> <frames.jsonl> <out_dir>
      [--mode pt16b4] [--pass main|macro] [--frames 0,1,2 | --times 3.0,15.9] [--preroll 6]

One pass renders one product: switching ovrtx between the two render
products costs about 8 s per switch, so the film is rendered as a main pass
and then a macro pass. Frames whose PNG already exists are skipped (resumable). Before the
first rendered frame of a run, and before each --times key frame, the
previous `--preroll` film frames are rendered and discarded, so every kept
frame is a steady-state sequential frame (see seq_probe in the README).
Run with the ImitationLab isaaclab env python (ovrtx 0.6).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

import render  # registers the ovrtx schema paths before any stage opens
from ovrtx import PrimMode, Semantic


class FilmCameras:
    def __init__(self, cine, mode):
        self.cine, self.r = cine, cine.renderer
        self.cams = {k: f"/World/Cameras/film_{k}" for k in ("main", "macro")}
        self.products = {k: f"film_{k}_{mode}" for k in ("main", "macro")}
        self.xform = {k: self.r.bind_attribute([p], "omni:xform", semantic=Semantic.XFORM_MAT4x4,
                                               prim_mode=PrimMode.EXISTING_ONLY) for k, p in self.cams.items()}
        self.r.write_attribute(list(self.cams.values()), "omni:resetXformStack", np.ones(2, dtype=np.bool_))

    def set(self, key, cam):
        T = np.asarray(cam["T_world_cam_usd"], np.float64)
        self.xform[key].write(np.ascontiguousarray(T.T[None]))  # Gf row-vector convention
        path, product = self.cams[key], f"/Render/{self.products[key]}"
        f32 = lambda v: np.array([v], np.float32)  # noqa: E731
        self.r.write_attribute([path], "focalLength", f32(cam["focal_mm"]))
        self.r.write_attribute([product], "omni:rtx:post:dof:focalLength", f32(cam["focal_mm"]))
        self.r.write_attribute([product], "omni:rtx:post:dof:fStop", f32(cam["fstop"]))
        self.r.write_attribute([product], "omni:rtx:post:dof:subjectDistance", f32(cam["focus_m"]))

    def unbind(self):
        for x in self.xform.values():
            x.unbind()


def depth_mm(depth):
    d = np.asarray(depth, np.float32)[..., 0] if np.ndim(depth) == 3 else np.asarray(depth, np.float32)
    d = np.where(np.isfinite(d) & (d > 0), np.rint(d * 1000.0), 0)
    return np.clip(d, 0, 65535).astype(np.uint16)


def stage_hdr(staging, name, hdr, dst):
    tmp = staging / f"{name}.tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, hdr=hdr.astype(np.float16), dst=np.array(str(dst)))
    os.replace(tmp, staging / f"{name}.npz")  # atomic: the converter never sees a partial file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trajectory")
    ap.add_argument("build")
    ap.add_argument("frames_jsonl")
    ap.add_argument("out")
    ap.add_argument("--mode", default="pt16b4")
    ap.add_argument("--frames")
    ap.add_argument("--times")
    ap.add_argument("--preroll", type=int, default=6)
    ap.add_argument("--pass", dest="which", choices=("main", "macro"), default="main")
    ap.add_argument("--tag", default="film")
    ap.add_argument("--steps", type=int, default=0,
                    help="fixed renderer steps per frame (Real-Time Path-Tracing: 1); 0 = until converged")
    ap.add_argument("--no-dof", action="store_true", help="disable the post-process depth of field")
    a = ap.parse_args()
    rows = [json.loads(line) for line in Path(a.frames_jsonl).read_text().splitlines()]
    out = Path(a.out)
    dirs = {k: out / k for k in ("main", "macro", "depth_main", "depth_macro", "staging")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    if a.times:
        keys = sorted({int(np.argmin([abs(r["time_s"] - float(t)) for r in rows])) for t in a.times.split(",")})
    elif a.frames:
        keys = sorted(int(f) for f in a.frames.split(","))
    else:
        keys = list(range(len(rows)))
    key = a.which
    if key == "macro":
        keys = [i for i in keys if rows[i]["macro"]["active"]]
    todo = [i for i in keys if not (dirs[key] / f"{i:05d}.png").exists()]
    cine = render.Cinema(a.trajectory, a.build)
    cams = FilmCameras(cine, a.mode)
    if a.no_dof:
        cine.renderer.write_attribute([f"/Render/{p}" for p in cams.products.values()], "omni:rtx:post:dof:enabled",
                                      np.zeros(2, dtype=np.bool_))
    shoot = (lambda p: cine.render_steps(p, a.steps)) if a.steps else cine.render  # noqa: E731
    log = open(out / f"render_{a.tag}_{key}.jsonl", "a")
    stats = dict(which=key, frames=0, preroll_frames=0, seconds=0.0)
    t_start = time.time()
    previous = None
    with render.VramPeak() as vram:
        for i in todo:
            if previous is None or i != previous + 1:
                for j in range(max(0, i - a.preroll), i):  # warm the renderer along the film path
                    cine.pose(rows[j]["tick"])
                    cams.set(key, rows[j][key])
                    shoot(cams.products[key])
                    stats["preroll_frames"] += 1
            previous = i
            row = rows[i]
            t0 = time.time()
            cine.pose(row["tick"])
            cams.set(key, row[key])
            r = shoot(cams.products[key])
            Image.fromarray(depth_mm(r["depth"])).save(dirs["depth_" + key] / f"{i:05d}.png")
            stage_hdr(dirs["staging"], f"{key}_{i:05d}", r["HdrColor"], dirs[key] / f"{i:05d}.png")
            record = dict(frame=i, tick=row["tick"], time_s=row["time_s"], product=cams.products[key],
                          render_s=round(r["seconds"], 3), steps=r["steps"], converged=r["converged"],
                          frame_s=round(time.time() - t0, 3), vram_peak_gpu_mib=vram.peak_total,
                          vram_peak_process_mib=vram.peak_process)
            log.write(json.dumps(record) + "\n")
            log.flush()
            stats["frames"] += 1
            if stats["frames"] % 50 == 0:
                print(json.dumps(record), flush=True)
    stats.update(seconds=round(time.time() - t_start, 1), peak_vram_gpu_mib=vram.peak_total,
                 peak_vram_process_mib=vram.peak_process, mode=a.mode, skipped=len(keys) - len(todo),
                 load_s=round(cine.load_s, 1), steps_per_frame=a.steps or "until converged",
                 dof=not a.no_dof)
    (out / f"render_{a.tag}_{key}_summary.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)
    cams.unbind()
    cine.close()


if __name__ == "__main__":
    main()
