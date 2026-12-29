"""Render dual-output (clean 1280x720 + onboard camera_head PiP) OVRTX 0.6.0 RTPT + AgX videos.

G1 records transforms at every physics tick. Semantic trials use the latest
recorded onboard sample with its acquisition time. Other G1 trials render
the inset after control. Vega captures the head inset online.

Runs inside each simulator's Isaac Lab 3.0 native environment:
  - simulators/g1_newton/native.sh .../render_showcase_videos.py --robot g1 ...
  - simulators/vega_wuji/native.sh .../render_showcase_videos.py --robot vega ...
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_W, OUT_H = 1280, 720
PIP_W = 368
MARGIN = 20
ACTIVE_PHASES = ("pick", "place", "reach_pose", "pre_grasp", "tactile_close", "press_until_click", "bimanual_coord")


def _ensure_paths(robot: str) -> None:
    root = Path(__file__).resolve().parents[3]
    kinex_sim = root / "kinex-sim"
    sim_pkg = kinex_sim / "simulators" / ("g1_newton" if robot == "g1" else "vega_wuji")
    for p in (kinex_sim / "src", sim_pkg):
        if str(p) not in sys.path:
            sys.path.append(str(p))


def _load_fonts():
    bold = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    reg = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    mono = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
    if bold.is_file() and reg.is_file() and mono.is_file():
        return (
            ImageFont.truetype(str(bold), 17),
            ImageFont.truetype(str(reg), 15),
            ImageFont.truetype(str(mono), 13),
        )
    fallback = ImageFont.load_default()
    return fallback, fallback, fallback


def _to_jsonable(val):
    if isinstance(val, dict):
        return {str(k): _to_jsonable(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_jsonable(v) for v in val]
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.generic):
        return val.item()
    return val


def _spawn_ffmpeg(out_path: Path, fps: int) -> subprocess.Popen:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "/usr/bin/ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{OUT_W}x{OUT_H}",
        "-r",
        str(fps),
        "-i",
        "-",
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
        str(out_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _g1_peak_tactile(sim) -> float:
    peak = 0.0
    for side in ("right", "left"):
        pkt = sim.episode.tactile(side)
        for z in pkt.get("zones", {}).values():
            peak = max(peak, float(z.get("normal_N", 0.0)))
    return peak


def _vega_peak_tactile(sim) -> float:
    return float(np.max(sim.episode.tactile()))


def _head_inset(rgb):
    h, w = rgb.shape[:2]
    size = PIP_W, round(PIP_W * h / w)
    return Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS).convert("RGBA")


def _archive_g1(path, sim, records):
    """Keep native-rate transforms separate from video playback and from the agent."""
    if len(records) != sim.steps + 1:
        raise ValueError("missing G1 poses")
    np.savez(path, xforms=np.stack([rec["xform"] for rec in records]),
             times_s=np.array([rec["sim_t"] for rec in records]),
             phases=np.array([rec["phase"] for rec in records]),
             paths=np.array(sim.renderer.paths), stage_dir=str(sim.renderer.folder),
             task=sim.task, seed=sim.seed)


def _video_samples(records, every):
    sampled = records[::every]
    if sampled[-1] is not records[-1]:
        sampled.append(records[-1])
    return sampled


def _replay_head(renderer, render_mod, records):
    """A review inset from FK, never an observation for decision making."""
    for i, rec in enumerate(records):
        renderer.xform.write(np.ascontiguousarray(rec["xform"], dtype=np.float64))
        dt = rec["sim_t"] - records[i-1]["sim_t"] if i else 0.
        hdr = renderer.render("camera_head", 5 if i == 0 else 1, delta_time=dt)["HdrColor"]
        rec["head_rgba"] = _head_inset(render_mod.agx_display(hdr))


def _recorded_head(folder, records):
    """Show only an already-acquired image. Label its exposure time even while it is held."""
    images = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as sample:
            images.append((float(sample["capture_s"]), path.with_suffix(".png")))
    if not images:
        return False
    idx = 0
    inset = Image.new("RGBA", (PIP_W, round(PIP_W * 9 / 16)), "#101820")
    label = "HEAD  /  NO SAMPLE"
    for rec in records:
        while idx < len(images) and images[idx][0] <= rec["sim_t"] + 1e-6:
            stamp, path = images[idx]
            with Image.open(path) as source:
                inset = _head_inset(np.asarray(source.convert("RGB")))
            label = f"HEAD  /  LAST SAMPLE  {stamp:.2f}s"
            idx += 1
        rec.update(head_rgba=inset, head_label=label)
    return True


def _vega_xform(sim, render_mod, physics_mod, layout_mod, eye_s: np.ndarray, target_s: np.ndarray) -> np.ndarray:
    r = sim.renderer
    q = sim.episode.body_q()[r.body_index]
    T = np.tile(np.eye(4), (len(q), 1, 1))
    for k, row in enumerate(q):
        T[k, :3, :3] = physics_mod.rot_xyzw(row[3:7])
        T[k, :3, 3] = row[:3]
    (x0, x1), (y0, y1) = render_mod.TABLE_XY
    tops = np.tile(np.eye(4), (len(r.tops), 1, 1))
    for k in range(len(r.tops)):
        tops[k, :3, 3] = (
            ((x0 + x1) / 2, (y0 + y1) / 2, layout_mod.TABLE_TOP_Z + 0.0012)
            if k == sim.world["tabletop"]
            else render_mod.PARKED + [0, 0, -k]
        )
    cam_T = dict(r.camera_T)
    for name in sim.cameras:
        cam_T[name] = sim.optical(name) @ render_mod.OPTICAL_TO_USD
    cam_T["spectator_main"] = render_mod.look_at(eye_s, target_s)
    cams = np.array([cam_T[n] for n in r.cameras])
    world = np.concatenate([T, tops, cams])
    return np.ascontiguousarray(world.transpose(0, 2, 1))


def _compose_pip(
    clean_img: Image.Image,
    head_resized_rgba: Image.Image,
    *,
    robot_label: str,
    task_id: str,
    seed: int,
    split: str,
    phase: str,
    sim_t: float,
    speedup: float,
    peak_n: float,
    fonts,
    head_replay: bool,
    head_label: str | None = None,
) -> Image.Image:
    font_bold, font_reg, font_mono = fonts
    canvas = clean_img.convert("RGBA")

    pip_w, pip_h = head_resized_rgba.size
    header_h = 24
    pad = 3
    box_w = pip_w + 2 * pad
    box_h = pip_h + header_h + 2 * pad
    box_x = OUT_W - MARGIN - box_w
    box_y = OUT_H - MARGIN - box_h

    overlay = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Bottom-right PiP backing + subtle crisp frame
    draw.rounded_rectangle(
        [box_x - 2, box_y - 2, box_x + box_w + 2, box_y + box_h + 2],
        radius=8,
        fill=(14, 17, 22, 225),
        outline=(230, 232, 236, 235),
        width=2,
    )
    label = head_label or ("HEAD CAMERA  /  REPLAY" if head_replay else "ONBOARD camera_head")
    draw.text((box_x + 10, box_y + 5), label, font=font_mono, fill=(230, 234, 240, 245))

    # Bottom-left minimal telemetry pill
    line1 = f"{robot_label}  |  {task_id}  (seed={seed}, {split})"
    line2 = f"phase: {phase}   |   t = {sim_t:5.1f}s ({speedup:.1f}x)   |   tactile: {peak_n:5.1f} N"
    b1 = draw.textbbox((0, 0), line1, font=font_bold)
    b2 = draw.textbbox((0, 0), line2, font=font_reg)
    pill_w = max(b1[2] - b1[0], b2[2] - b2[0]) + 28
    pill_h = 56
    pill_x = MARGIN
    pill_y = OUT_H - MARGIN - pill_h
    draw.rounded_rectangle(
        [pill_x, pill_y, pill_x + pill_w, pill_y + pill_h],
        radius=10,
        fill=(14, 17, 22, 200),
        outline=(230, 232, 236, 130),
        width=1,
    )
    draw.text((pill_x + 14, pill_y + 8), line1, font=font_bold, fill=(244, 246, 250, 250))
    draw.text((pill_x + 14, pill_y + 31), line2, font=font_reg, fill=(195, 210, 228, 245))

    canvas = Image.alpha_composite(canvas, overlay)
    canvas.paste(head_resized_rgba, (box_x + pad, box_y + header_h + pad))
    return canvas.convert("RGB")


def _pick_verify_idx(records: list[dict]) -> int:
    if not records:
        return 0
    tactile_hits = [i for i, r in enumerate(records) if r["peak_n"] > 1.0]
    if tactile_hits:
        return tactile_hits[len(tactile_hits) // 2]
    active_hits = [i for i, r in enumerate(records) if any(k in r["phase"] for k in ACTIVE_PHASES)]
    if active_hits:
        return active_hits[len(active_hits) // 2]
    return len(records) // 2


def run_recording(args, *, grasp_guard=None, agent=None) -> dict:
    if min(args.fps, args.sample_every, args.rtpt_steps) < 1:
        raise ValueError("fps, sample interval and render steps must be positive")
    _ensure_paths(args.robot)
    fonts = _load_fonts()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_mp4 = out_dir / f"{args.name}_clean.mp4"
    pip_mp4 = out_dir / f"{args.name}_pip.mp4"
    verify_clean = out_dir / f"{args.name}_verify_clean.png"
    verify_pip = out_dir / f"{args.name}_verify_pip.png"
    meta_path = out_dir / f"{args.name}_meta.json"

    if args.robot == "g1":
        from kinex_sim_g1_newton import render as render_mod
        from kinex_sim_g1_newton.backend import G1NewtonSim

        sim = G1NewtonSim(max_steps=args.max_steps, render_enabled=True)
        robot_label = "Unitree G1 + Inspire RH56"
        action_op = "g1/execute_skill"
        physics_mod = layout_mod = None
    else:
        from kinex_sim_vega_wuji import layout as layout_mod
        from kinex_sim_vega_wuji import physics as physics_mod
        from kinex_sim_vega_wuji import render as render_mod
        from kinex_sim_vega_wuji.backend import VegaWujiSim

        sim = VegaWujiSim(max_steps=args.max_steps, render_enabled=True)
        robot_label = "Dexmate Vega 1U + Dual Wuji 2.1"
        action_op = "vega/execute_skill"

    t_start = time.time()
    sim.reset(args.task, args.seed)
    if grasp_guard is not None:
        if args.robot == "g1":
            sim.ctx.grasp_guard = grasp_guard
        else:
            sim.approach_guard = grasp_guard
    sim.configure_spectators(views=("spectator_main",))

    if args.robot == "vega":
        eye_s = np.array([-0.55, 0.55, 1.45], dtype=float)
        target_s = np.array([0.35, -0.2, 0.8], dtype=float)
        sim.renderer.tabletop = sim.world["tabletop"]

    if agent is None:
        sim.start(action_op, {"skill": sim.skill, "finish": True})
    else:
        assert args.robot == "g1" and grasp_guard is None
        from kinex_sim_g1_newton import agent_actions
        agent_actions.start(sim, action_op, agent)
    speedup = (args.sample_every * float(sim.period)) * float(args.fps)
    delta_t = max(1, args.sample_every) * float(sim.period)

    # ------------------------------------------------------------------ Pass 1: physics and transform capture
    records: list[dict] = []
    t_p1 = time.time()

    def sample_pass1() -> None:
        if args.robot == "g1":
            head_resized = None
            xform_mat = sim.spectator_xform()
            phase = str(sim.ctx.phase)
            peak_n = _g1_peak_tactile(sim)
        else:
            head_resized = _head_inset(sim.sensor_frame("camera_head", steps=1)[0])
            xform_mat = _vega_xform(sim, render_mod, physics_mod, layout_mod, eye_s, target_s)
            phase = str(sim.phase)
            peak_n = _vega_peak_tactile(sim)

        records.append(
            {
                "xform": xform_mat,
                "head_rgba": head_resized,
                "phase": phase,
                "sim_t": float(sim.time_s),
                "peak_n": float(peak_n),
            }
        )
        # Keep an atomic spectator checkpoint for interrupted fresh runs.
        # Never expose it to the agent or accept it as an episode verdict.
        if agent is not None and len(records) % 500 == 0:
            pending = out_dir / f"{args.name}_pending.npz"
            _archive_g1(pending, sim, records)
            pending.replace(out_dir / f"{args.name}_partial.npz")
        if len(records) % 50 == 0:
            print(
                f"[{args.name}][pass1] sampled={len(records)} step={sim.steps} sim_t={sim.time_s:.2f}s "
                f"phase={phase} peak_N={peak_n:.1f} elapsed={time.time() - t_p1:.1f}s",
                flush=True,
            )

    # Simulation-only evaluator. These rows stay out of the controller, decision
    # socket and episode beliefs. Save them only once all actions have finished.
    carry_trace = []
    while not sim.done:
        if args.robot == "g1" or sim.steps % args.sample_every == 0:
            sample_pass1()
        sim.step(None)
        if agent is not None and args.task == "g1_newton/async-moving-target":
            ep = sim.episode
            carry_trace.append(dict(tick=int(sim.steps), phase=sim.ctx.phase, base=ep.pose().tolist(),
                                    cylinder=ep.object_pose("target_object")[0].tolist(),
                                    carried=bool(ep.carried("target_object")),
                                    opposed=bool(ep.tactile()["opposed_contact"])))
    sample_pass1()
    if carry_trace:
        with (out_dir / "offline_carry.jsonl").open("x") as stream:
            for sample in carry_trace:
                stream.write(json.dumps(sample, allow_nan=False) + "\n")

    trace_path = out_dir / f"{args.name}_third_person_trace.npz"
    if args.robot == "g1":
        _archive_g1(trace_path, sim, records)
        if agent is not None:
            (out_dir / f"{args.name}_partial.npz").unlink(missing_ok=True)
        records = _video_samples(records, args.sample_every)

    pass1_wall_s = time.time() - t_p1
    measures = _to_jsonable(sim.measures())
    steps_total = int(sim.steps)
    sim_time_s = float(sim.time_s)
    split_str = str(sim.world["split"])
    if agent is not None:
        # Rendering may be interrupted after all physics and scoring have finished.
        # Keep the original verdict independent of the video completion manifest.
        verdict = dict(task=args.task, seed=args.seed, split=split_str, steps=steps_total,
                       sim_time_s=sim_time_s, frames=len(records), fps=int(args.fps),
                       sample_every=int(args.sample_every), measures=measures)
        checkpoint = out_dir / f"{args.name}_pass1.json"
        temporary = checkpoint.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(verdict, indent=2))
        temporary.replace(checkpoint)
    print(
        f"[{args.name}][pass1] DONE frames={len(records)} steps={steps_total} sim_t={sim_time_s:.2f}s "
        f"passed={measures.get('passed', False)} wall={pass1_wall_s:.1f}s",
        flush=True,
    )

    # ------------------------------------------------------------------ Pass 2: single switch to spectator_main
    t_p2 = time.time()
    product = "spectator_main"
    if args.robot == "g1":
        if not (getattr(agent, "onboard", None) and _recorded_head(agent.onboard, records)):
            _replay_head(sim.renderer, render_mod, records)
        # Match the native 720p render product to the encoder, using the follow pose.
        product = "spectator_aux"
        r = sim.renderer
        dst, src = (r.paths.index(r.cameras[n]) for n in (product, "spectator_main"))
        for rec in records:
            rec["xform"] = np.ascontiguousarray(rec["xform"], dtype=np.float64)
            rec["xform"][dst] = rec["xform"][src]
    proc_clean = _spawn_ffmpeg(clean_mp4, args.fps)
    proc_pip = _spawn_ffmpeg(pip_mp4, args.fps)
    render_times = []
    frame_count = 0
    verify_idx = _pick_verify_idx(records)

    try:
        # 4 preroll steps on frame 0 to absorb the single OVRTX product switch and warm RTPT
        for _ in range(4):
            sim.renderer.xform.write(records[0]["xform"])
            sim.renderer.render(product, 1, delta_time=delta_t)

        for i, rec in enumerate(records):
            tf0 = time.time()
            sim.renderer.xform.write(rec["xform"])
            hdr = sim.renderer.render(product, args.rtpt_steps, delta_time=delta_t)["HdrColor"]
            rgb = render_mod.agx_display(hdr)
            clean_img = Image.fromarray(rgb)
            if clean_img.size != (OUT_W, OUT_H):
                clean_img = clean_img.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)
            render_times.append(time.time() - tf0)

            pip_img = _compose_pip(
                clean_img,
                rec["head_rgba"],
                robot_label=robot_label,
                task_id=args.task,
                seed=args.seed,
                split=split_str,
                phase=rec["phase"],
                sim_t=rec["sim_t"],
                speedup=speedup,
                peak_n=rec["peak_n"],
                fonts=fonts,
                head_replay=args.robot == "g1",
                head_label=rec.get("head_label"),
            )
            proc_clean.stdin.write(clean_img.tobytes())
            proc_pip.stdin.write(pip_img.tobytes())
            frame_count += 1

            if i == verify_idx:
                clean_img.save(verify_clean)
                pip_img.save(verify_pip)

            if frame_count % 50 == 0 or frame_count == len(records):
                mean_r = float(np.mean(render_times[-50:]))
                print(
                    f"[{args.name}][pass2] rendered={frame_count}/{len(records)} render_avg={mean_r:.3f}s/f "
                    f"elapsed={time.time() - t_p2:.1f}s",
                    flush=True,
                )

    finally:
        for p in (proc_clean, proc_pip):
            if p.stdin:
                p.stdin.close()
        rc_c = proc_clean.wait()
        rc_p = proc_pip.wait()
        sim.close()

    pass2_wall_s = time.time() - t_p2
    summary = {
        "name": args.name,
        "robot": args.robot,
        "task": args.task,
        "seed": args.seed,
        "split": split_str,
        "steps": steps_total,
        "sim_time_s": sim_time_s,
        "frames": int(frame_count),
        "fps": int(args.fps),
        "sample_every": int(args.sample_every),
        "speedup_x": round(speedup, 2),
        "video_s": round(frame_count / args.fps, 2),
        "rtpt_steps": int(args.rtpt_steps),
        "verify_idx": int(verify_idx),
        "pass1_wall_s": round(pass1_wall_s, 2),
        "pass2_wall_s": round(pass2_wall_s, 2),
        "mean_render_s_per_frame": round(float(np.mean(render_times)) if render_times else 0.0, 4),
        "wall_s": round(time.time() - t_start, 2),
        "passed": bool(measures.get("passed", False)),
        "measures": measures,
        "outputs": {
            "clean_mp4": str(clean_mp4),
            "pip_mp4": str(pip_mp4),
            "verify_clean": str(verify_clean),
            "verify_pip": str(verify_pip),
        },
    }
    if args.robot == "g1":
        summary["inset"] = "latest_onboard_sample" if "head_label" in records[0] else "camera_pose_replay"
        summary["outputs"]["trace"] = str(trace_path)
        summary["trace_hz"] = 1. / float(sim.period)
        summary["head_inset"] = ("recorded onboard samples" if "head_label" in records[0]
                                 else "offline replay")
    meta_path.write_text(json.dumps(summary, indent=2))
    if rc_c != 0 or rc_p != 0:
        raise RuntimeError(f"ffmpeg failed: clean={rc_c}, pip={rc_p}")
    print(
        f"[{args.name}] COMPLETE passed={summary['passed']} frames={frame_count} video={summary['video_s']}s "
        f"render_avg={summary['mean_render_s_per_frame']}s/f total_wall={summary['wall_s']}s",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", required=True, choices=("g1", "vega"))
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out-dir", default="/home/fwu91/Documents/AgenticRobotics/kinex/logs/dual_robot_showcase_videos")
    parser.add_argument("--sample-every", type=int, help="Physics ticks per video frame")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--rtpt-steps", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=8000)
    args = parser.parse_args()
    if args.sample_every is None:
        args.sample_every = 2 if args.robot == "g1" else 6
    run_recording(args)


if __name__ == "__main__":
    main()
