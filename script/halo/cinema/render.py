"""ovrtx path-traced replay of a recorded HALO trajectory (no pxr at render time).

SIMULATION-ONLY OFFLINE RENDERING. Reads `stage.usdc` and `bindings.npz`
from stage.py and drives every robot link and prop body from the recorded
MJCF body poses (`xpos`, `xquat`) of `trajectory_50hz.npz`: no forward
kinematics, no mimic-joint reconstruction.

  python render.py parity <trajectory.npz> <build_dir>
      Beauty at 128 spp plus per-group depth silhouettes from the exact
      MuJoCo parity camera -> build/ovrtx_parity.npz
  python render.py bench  <trajectory.npz> <build_dir> <out.json>
      1920x1080 PathTracing seconds per frame and peak VRAM at 32/64/128 spp.
  python render.py hero   <trajectory.npz> <build_dir>
      The hero stills at 128 spp -> build/<shot>.npz (HdrColor, depth)

Run with the ImitationLab isaaclab env python (ovrtx 0.6).
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

import ovrtx  # noqa: E402

ovrtx.register_schema_paths()  # before any stage is opened
from ovrtx import (Device, PrimMode, Renderer, RendererConfig, Semantic,  # noqa: E402
                   TextureStreamingMode)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shots  # noqa: E402

GROUP_LINKS = dict(palm=lambda n: n == "right_hand_base_link",
                   fingers=lambda n: n.startswith("R_"))


class Cinema:
    def __init__(self, trajectory, build):
        self.build = Path(build)
        self.trajectory = np.load(trajectory)
        config = RendererConfig(texture_streaming_mode=TextureStreamingMode.SYNCHRONOUS, keep_system_alive=True,
                                suppress_deprecation_warnings=True, enable_pathtracing=True, active_cuda_gpus="0")
        t0 = time.time()
        self.renderer = Renderer(config)
        self.renderer.open_usd(str(self.build / "stage.usdc"))
        self.load_s = time.time() - t0
        b = np.load(self.build / "bindings.npz")
        names = list(self.trajectory["body_names"])
        self.links = [str(p) for p in b["links"]]
        self.drivers = np.array([names.index(str(n)) for n in b["drivers"]])  # trajectory body index
        self.corrections = b["corrections"]
        self.bodies = [str(n) for n in b["bodies"]]
        self.body_paths = [str(p) for p in b["body_paths"]]
        self.body_index = np.array([names.index(n) for n in self.bodies])
        self.paths = self.links + self.body_paths
        self.xform = self.renderer.bind_attribute(self.paths, "omni:xform", semantic=Semantic.XFORM_MAT4x4,
                                                  prim_mode=PrimMode.EXISTING_ONLY)
        self.renderer.write_attribute(self.paths, "omni:resetXformStack", np.ones(len(self.paths), dtype=np.bool_))
        self.frame = None

    def world(self, frame):
        """Column-vector world matrices of every bound prim at a frame."""
        xpos, xquat = self.trajectory["xpos"][frame], self.trajectory["xquat"][frame]
        T = np.tile(np.eye(4), (len(xpos), 1, 1))
        for i, q in enumerate(xquat):
            T[i, :3, :3] = shots.rotation(q)
        T[:, :3, 3] = xpos
        return np.concatenate([T[self.drivers] @ self.corrections, T[self.body_index]])

    def pose(self, frame):
        # Gf / omni:xform convention: row vectors, translation in the last row.
        self.xform.write(np.ascontiguousarray(self.world(frame).transpose(0, 2, 1)))
        self.frame = frame

    def visible(self, paths, on):
        if paths:
            token = "inherited" if on else "invisible"
            self.renderer.write_attribute(list(paths), "visibility", [token] * len(paths),
                                          semantic=Semantic.TOKEN_STRING)

    def render(self, product, max_steps=400):
        product = f"/Render/{product}"
        t0 = time.time()
        steps = 0
        while True:
            out = self.renderer.step(render_products={product}, delta_time=1 / 50 if steps == 0 else 0.0)
            frame = out[product].frames[-1]
            steps += 1
            if frame.converged or steps >= max_steps:
                break
        result = dict(steps=steps, converged=bool(frame.converged))
        for key, var in frame.render_vars.items():
            with var.map(device=Device.CPU) as mapped:
                result[key.split("/")[-1]] = np.from_dlpack(mapped).copy()
        # step() returns before the GPU finishes; the CPU map waits for it, so time through the readback.
        result["seconds"] = time.time() - t0
        return result

    def render_steps(self, product, steps):
        """Step a product a fixed number of times (Real-Time Path-Tracing
        accumulates across steps of an unchanged frame) and read the last."""
        product = f"/Render/{product}"
        t0 = time.time()
        for k in range(steps):
            out = self.renderer.step(render_products={product}, delta_time=1 / 50 if k == 0 else 0.0)
        frame = out[product].frames[-1]
        result = dict(steps=steps, converged=bool(frame.converged))
        for key, var in frame.render_vars.items():
            with var.map(device=Device.CPU) as mapped:
                result[key.split("/")[-1]] = np.from_dlpack(mapped).copy()
        result["seconds"] = time.time() - t0  # includes the readback, which waits for the GPU
        return result

    def close(self):
        self.xform.unbind()
        self.renderer.destroy()


class VramPeak:
    """Poll nvidia-smi for the GPU's used memory and this process's share."""

    def __init__(self, period=.1):
        self.period, self.peak_total, self.peak_process, self._stop = period, 0, 0, threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        pid = str(os.getpid())
        while not self._stop.is_set():
            try:
                total = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                        "-i", "0"], capture_output=True, text=True, timeout=5).stdout.split()
                apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                       "--format=csv,noheader,nounits", "-i", "0"],
                                      capture_output=True, text=True, timeout=5).stdout.splitlines()
                self.peak_total = max(self.peak_total, int(total[0]))
                for line in apps:
                    p, mem = [x.strip() for x in line.split(",")]
                    if p == pid:
                        self.peak_process = max(self.peak_process, int(mem))
            except Exception:  # noqa: BLE001 - polling is best effort
                pass
            self._stop.wait(self.period)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.thread.join()


def gpu_name():
    return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader",
                           "-i", "0"], capture_output=True, text=True).stdout.strip()


def parity(trajectory, build):
    cine = Cinema(trajectory, build)
    camera = json.loads(str(np.load(Path(build) / "parity_mujoco.npz")["camera"]))
    cine.pose(camera["frame"])
    beauty = cine.render("parity")
    print(json.dumps(dict(beauty_s=round(beauty["seconds"], 2), steps=beauty["steps"])), flush=True)
    link_names = [p.split("/")[-1] for p in cine.links]
    groups = dict(robot=cine.links, palm=[p for p, n in zip(cine.links, link_names) if GROUP_LINKS["palm"](n)],
                  fingers=[p for p, n in zip(cine.links, link_names) if GROUP_LINKS["fingers"](n)],
                  block=["/World/Bodies/dex_object"],
                  stands=["/World/Bodies/source_stand", "/World/Bodies/target_stand", "/World/Bodies/target_pad"])
    hidden = set(json.loads((Path(build) / "stage_summary.json").read_text())["hidden_links"])
    shown = [p for p in cine.links if p.split("/")[-1] not in hidden]
    groups = {k: [p for p in v if p.split("/")[-1] not in hidden] for k, v in groups.items()}
    foreground = shown + cine.body_paths
    cine.visible(["/World/Room"], False)
    depth = {"foreground": cine.render("parity_mask")["depth"][..., 0]}
    for name, members in groups.items():
        cine.visible([p for p in foreground if p not in members], False)
        depth[name] = cine.render("parity_mask")["depth"][..., 0]
        cine.visible(foreground, True)
    cine.visible(["/World/Room"], True)
    masks = {}
    for name in groups:
        d, all_ = depth[name], depth["foreground"]
        # Front-most surface belongs to the group (same occlusion rule as MuJoCo segmentation).
        masks[name] = np.isfinite(d) & np.isfinite(all_) & (np.abs(d - all_) <= 2e-3 + 1e-3 * all_)
    np.savez_compressed(Path(build) / "ovrtx_parity.npz", hdr=beauty["HdrColor"].astype(np.float32),
                        depth=beauty["depth"][..., 0], **{"mask_" + k: v for k, v in masks.items()})
    print(json.dumps({k: int(v.sum()) for k, v in masks.items()}))
    cine.close()


def bench(trajectory, build, out):
    t_init = time.time()
    cine = Cinema(trajectory, build)
    data = cine.trajectory
    frames = [shots.frame_at(data, t) for t in (21.90, 21.94, 21.98, 22.02, 22.06)]
    cine.pose(frames[0])
    warm = cine.render("bench_32")  # first render compiles shaders and bakes the dome
    report = dict(gpu=gpu_name(), resolution=[1920, 1080], rendermode="PathTracing", max_bounces=6,
                  denoiser="OptiX (non-temporal), blendFactor 0.15", samples_per_iteration=8,
                  camera="hero_wide (50 mm, f/5.6 DoF)", trajectory_frames=frames,
                  frame_times_s=[float(data["time_s"][f]) for f in frames],
                  startup=dict(renderer_init_and_open_s=round(cine.load_s, 2),
                               first_render_s=round(warm["seconds"], 2),
                               process_to_first_frame_s=round(time.time() - t_init, 2)),
                  runs={})
    for spp in (32, 64, 128):
        cine.pose(frames[-1])
        cine.render(f"bench_{spp}")  # product warm-up (allocation), not timed
        times, converged = [], []
        with VramPeak() as vram:
            for f in frames:
                cine.pose(f)
                r = cine.render(f"bench_{spp}")
                times.append(round(r["seconds"], 3))
                converged.append(r["converged"])
        report["runs"][str(spp)] = dict(seconds_per_frame=times, mean_s=round(float(np.mean(times)), 3),
                                        median_s=round(float(np.median(times)), 3), all_converged=all(converged),
                                        peak_vram_gpu_total_mib=vram.peak_total,
                                        peak_vram_process_mib=vram.peak_process)
        print(json.dumps({spp: report["runs"][str(spp)]}), flush=True)
    Path(out).write_text(json.dumps(report, indent=1))
    cine.close()


def hero(trajectory, build, only=None):
    cine = Cinema(trajectory, build)
    cameras = json.loads((Path(build) / "stage_summary.json").read_text())["cameras"]
    for name, shot in cameras.items():
        if name == "parity" or (only and name not in only):
            continue
        cine.pose(shot["frame"])
        r = cine.render(name)
        np.savez_compressed(Path(build) / f"{name}.npz", hdr=r["HdrColor"].astype(np.float32),
                            depth=r["depth"][..., 0], frame=shot["frame"])
        print(json.dumps(dict(shot=name, frame=shot["frame"], seconds=round(r["seconds"], 2), steps=r["steps"],
                              converged=r["converged"])), flush=True)
    cine.close()


def compare(trajectory, build, out_dir):
    """Render hero_mid_grasp in each film mode candidate; time and VRAM each."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cine = Cinema(trajectory, build)
    shot = json.loads((Path(build) / "stage_summary.json").read_text())["cameras"]["hero_mid_grasp"]
    cine.pose(shot["frame"])
    cine.render("check_pt32b6")  # warm-up: shader compile and dome bake, not timed
    report = {}
    runs = [("check_pt32b6", None), ("check_pt16b4", None), ("check_rtpt", 1), ("check_rtpt", 4),
            ("check_rtpt", 8), ("check_rtpt", 32)]
    for product, steps in runs:
        name = product + (f"_{steps}steps" if steps else "")
        timings = []
        with VramPeak() as vram:
            # Pre-roll along the film path (stride 2) so timings and images are steady-state sequential frames.
            for f in range(shot["frame"] - 16, shot["frame"] + 1, 2):
                cine.pose(f)
                r = cine.render_steps(product, steps) if steps else cine.render(product)
                timings.append(round(r["seconds"], 3))
        np.savez_compressed(out_dir / f"{name}.npz", hdr=r["HdrColor"].astype(np.float32), depth=r["depth"][..., 0])
        report[name] = dict(seconds_per_frame=timings, mean_s=round(float(np.mean(timings[1:])), 3),
                            steps=r["steps"], converged=r["converged"],
                            peak_vram_gpu_total_mib=vram.peak_total, peak_vram_process_mib=vram.peak_process)
        print(json.dumps({name: report[name]}), flush=True)
    (out_dir / "compare.json").write_text(json.dumps(report, indent=1))
    cine.close()


if __name__ == "__main__":
    mode, *rest = sys.argv[1:]
    if mode == "parity":
        parity(*rest)
    elif mode == "bench":
        bench(*rest)
    elif mode == "compare":
        compare(*rest)
    elif mode == "hero":
        hero(rest[0], rest[1], rest[2:] or None)
    else:
        raise SystemExit(__doc__)
