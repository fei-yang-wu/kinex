"""Per-frame data for the AR cognition HUD, from onboard records only.

SIMULATION-ONLY OFFLINE RENDERING. Hardware-readiness: every number the HUD
shows comes from what the robot itself recorded, never from the simulator's
privileged state:

  trajectory_50hz.npz  tactile_json   Inspire RH56DFTP per-zone NORMAL force
                                      (N), contact flag and centre of
                                      pressure in the wrist frame, digit
                                      status, reflex events (no shear, no
                                      friction ratio, no object pose)
                       phase          the skill's own phase label
  trajectory_50hz_timeline.json       BeliefGraph estimates (RGB-D vision,
                                      re-observation, observe_contact fusion),
                                      task-graph node status, tactile events
  pip_frames_capture/manifest.jsonl   onboard camera_head frames and the
                                      on-robot HSV detector boxes

The film camera (frames.jsonl K, T_world_cam) is a rendering device, not a
robot sensor: it is used only to project the belief into the picture.
`world.judge` (an offline evaluator) is never read.

  python hud_data.py data <trajectory.npz> <timeline.json> <frames.jsonl> <pip_manifest.jsonl> <out.json>
      Also writes <out>.js (window.HUD = ...) for the page.
  python hud_data.py occluders <robot_masks_dir> <depth_main_dir> <out_dir>
      G1-only occluder depth per film frame: the ovrtx DistanceToImagePlaneSD
      depth (mm) where the robot silhouette is, else 0; stored as 8-bit RGB
      PNG with R = mm >> 8, G = mm & 255 so the browser reads it losslessly.
"""
import json
import sys
from pathlib import Path

import numpy as np

ZONES = ("thumb", "index", "middle", "ring", "pinky", "palm")
NODES = (("perceive_dex_rgbd", "Perceive"), ("dex_pick", "Pick"), ("dex_place", "Place"), ("verify_mission", "Verify"))
TACTILE_CLOCK_OFFSET_S = .60  # tactile_json time_s minus npz time_s (same tick)
SIGMA_SCALE = 3 * 8  # the ellipsoid is drawn at 3 sigma, magnified x8


def events(timeline):
    ev = timeline["events"]
    out = dict(graph=[], vision=None, insufficient=None, reaim=None, contact=None, place_start=None, verified=None)
    saved = False  # node states before this episode's task_graph save belong to the previous episode
    for e in ev:
        saved = saved or (e["tool"] == "task_graph" and e["action"] == "save")
        if saved and e.get("graph_nodes"):
            out["graph"].append((e["sim_t_s"], {n["id"]: n["status"] for n in e["graph_nodes"]}))
        r = e.get("result_summary") or {}
        a = e["action"]
        if a.startswith("camera_head/rgbd") and "derived_beliefs" in r:
            stats = r["perception_stats"]
            out["vision"] = dict(t=e["sim_t_s"], xyz=r["derived_beliefs"]["dex.pick"]["obj_xyz"],
                                 cov=np.diag(r["derived_beliefs"]["dex.pick"]["cov_diag"]).tolist(),
                                 target_xyz=r["derived_beliefs"]["target.place"]["target_xyz"],
                                 target_cov=np.diag(r["derived_beliefs"]["target.place"]["cov_diag"]).tolist(),
                                 cov_trace_before=stats["cov_trace_before"], cov_trace_after=stats["cov_trace_after"],
                                 cameras=stats["cameras_used"])
        elif a == "tactile.GRASP_INSUFFICIENT_CONTACTS":
            d = r["attempt"]
            out["insufficient"] = dict(t=e["sim_t_s"], m2=d["contact_guard"]["m2"], tau2=d["contact_guard"]["tau2"],
                                       empty=d["diagnostic"]["empty_closed"])
        elif a == "tactile.TACTILE_REAIM":
            ro = r["reaim"]["reobserve"]
            out["reaim"] = dict(t=e["sim_t_s"], xyz=ro["derived_beliefs"]["dex.pick"]["obj_xyz"],
                                cov=np.diag(ro["derived_beliefs"]["dex.pick"]["cov_diag"]).tolist(),
                                cameras=ro["perception_stats"]["cameras_used"])
        elif a == "belief.observe_contact" and "contact" in r:
            c, b = r["contact"], r["derived_beliefs"]["dex.pick"]
            out["contact"] = dict(t=e["sim_t_s"], contact_time_tactile_s=c["contact_time_s"], xyz=b["obj_xyz"],
                                  cov=np.diag(b["cov_diag"]).tolist(), vision_xyz=b["vision_xyz"],
                                  contact_xyz=c["object_center_fk"], contact_cov=c["contact_cov"],
                                  trace_vision=c["cov_trace_after_vision"], trace_tactile=c["cov_trace_after_tactile"],
                                  source=c["source"], confirmed=c["contact_confirmed"])
        elif a == "g1.execute_skill(dex_place)":
            out["place_start"] = e["sim_t_s"]
    for t, nodes in out["graph"]:
        if nodes.get("verify_mission") == "done" and out["verified"] is None:
            out["verified"] = t
    return out


def graph_at(graph, t):
    state = {k: "pending" for k, _ in NODES}
    for ts, nodes in graph:
        if ts > t:
            break
        state = nodes
    return [dict(id=k, label=label, status=state.get(k, "pending")) for k, label in NODES]


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def belief_at(ev, t):
    """Which belief ellipsoid(s) to draw, their colour state and opacities."""
    v, ins, re, con = ev["vision"], ev["insufficient"], ev["reaim"], ev["contact"]
    out = []
    if t < v["t"]:
        return out, dict(state="perceiving", label="RGB-D · ACQUIRING", tone="neutral")
    if t < ins["t"]:
        k = smoothstep((t - v["t"]) / .35)
        out.append(dict(key="vision", xyz=v["xyz"], cov=v["cov"], tone="sky", alpha=float(k),
                        pulse=float(np.exp(-(t - v["t"]) / .5))))
        return out, dict(state="rgbd_lock", label="RGB-D LOCK", tone="sky")
    if t < re["t"]:
        out.append(dict(key="vision", xyz=v["xyz"], cov=v["cov"], tone="amber", alpha=1.0,
                        pulse=float(.5 + .5 * np.cos(2 * np.pi * (t - ins["t"]) / .5))))
        return out, dict(state="insufficient", label="GRASP_INSUFFICIENT_CONTACTS", tone="amber")
    if t < con["t"]:
        k = smoothstep((t - re["t"]) / .35)
        if k < 1:
            out.append(dict(key="vision", xyz=v["xyz"], cov=v["cov"], tone="amber", alpha=float(1 - k), pulse=0.))
        pulse_window = t - re["t"] < .7
        out.append(dict(key="reaim", xyz=re["xyz"], cov=re["cov"], tone="amber" if pulse_window else "sky",
                        alpha=float(k), pulse=float(.5 + .5 * np.cos(2 * np.pi * (t - re["t"]) / .35)) if pulse_window else 0.))
        label = "TACTILE_REAIM · RE-OBSERVE" if pulse_window else "RE-OBSERVED · " + " + ".join(
            c.replace("camera_", "") for c in re["cameras"]).upper()
        return out, dict(state="reaim", label=label, tone="amber" if pulse_window else "sky")
    # observe_contact: fused belief (emerald); the vision belief it replaced fades out.
    k = smoothstep((t - con["t"]) / .4)
    if k < 1:
        out.append(dict(key="vision", xyz=re["xyz"], cov=re["cov"], tone="sky", alpha=float(1 - k), pulse=0.))
    hold_end = ev["place_start"] + 3.3  # the pick belief is consumed once the carry begins
    fade = 1 - smoothstep((t - hold_end) / .8)
    out.append(dict(key="fused", xyz=con["xyz"], cov=con["cov"], tone="emerald", alpha=float(k * fade),
                    pulse=float(np.exp(-(t - con["t"]) / .6))))
    if t > hold_end:
        g = smoothstep((t - hold_end - .4) / .8)
        done = ev["verified"] is not None and t >= ev["verified"]
        out.append(dict(key="target", xyz=v["target_xyz"], cov=v["target_cov"], tone="emerald" if done else "sky",
                        alpha=float(g), pulse=0.))
        return out, dict(state="place", label="TARGET.PLACE · RGB-D" if not done else "PLACED · VERIFIED",
                         tone="emerald" if done else "sky", key="target")
    return out, dict(state="contact", label="CONTACT CONFIRMED · Σ vis→tac", tone="emerald")


def tactile_at(tactile, tick):
    raw = str(tactile[tick])
    if not raw or raw == "null":
        return None
    d = json.loads(raw)
    zones = {z: dict(n=round(float(d["zones"][z]["normal_N"]), 2), active=bool(d["zones"][z]["active"]),
                     cop=None if d["zones"][z]["cop_wrist_m"] is None else [round(float(c), 4) for c in d["zones"][z]["cop_wrist_m"]])
             for z in ZONES}
    digits = {k: v["status"] for k, v in d.get("digits", {}).items()}
    reflex = d.get("reflex") or {}
    return dict(zones=zones, digits=digits, opposed=bool(d.get("opposed_contact")),
                reflex_event=reflex.get("last_event"), slip_arrests=reflex.get("slip_arrests"),
                tactile_time_s=round(float(d["time_s"]), 2))


def main(trajectory, timeline_path, frames_jsonl, pip_manifest, out):
    traj = np.load(trajectory)
    tactile, phase, time_s = traj["tactile_json"], traj["phase"], traj["time_s"]
    ev = events(json.loads(Path(timeline_path).read_text()))
    rows = [json.loads(line) for line in Path(frames_jsonl).read_text().splitlines()]
    pip = [json.loads(line) for line in Path(pip_manifest).read_text().splitlines()]
    pip_t = np.array([p["sim_t_s"] for p in pip])
    # Onboard camera_head PiP while the robot perceives / re-observes.
    perceive = [(ev["vision"]["t"] - 1.0, ev["vision"]["t"] + .55), (ev["insufficient"]["t"] - .05, ev["reaim"]["t"] + .55)]
    frames = []
    for row in rows:
        # A 25 fps film frame stands for the two 50 Hz ticks it spans: events up to the end
        # of its interval (+20 ms, i.e. the next tick) show in it.
        t_frame, tick = row["time_s"], row["tick"]
        t = t_frame + .02
        ells, status = belief_at(ev, t)
        tac = tactile_at(tactile, tick)
        event = None
        if ev["insufficient"]["t"] <= t < ev["reaim"]["t"]:
            event = dict(text="GRASP_INSUFFICIENT_CONTACTS", tone="amber",
                         detail=f"m² {ev['insufficient']['m2']:.0f} > τ² {ev['insufficient']['tau2']:.0f}")
        elif ev["reaim"]["t"] <= t < ev["reaim"]["t"] + 1.6:
            event = dict(text="TACTILE_REAIM", tone="amber", detail="re-observe · camera_chest")
        elif tac and tac["reflex_event"] == "GRASP_CONFIRMED" and t < ev["contact"]["t"]:
            event = dict(text="GRASP_CONFIRMED", tone="emerald", detail="opposed contact" if tac["opposed"] else "")
        elif ev["contact"]["t"] <= t < ev["contact"]["t"] + 4:
            event = dict(text="OBSERVE_CONTACT", tone="emerald", detail="contact_confirmed · cop_midpoint")
        card = None
        if any(a <= t < b for a, b in perceive):
            j = int(np.argmin(np.abs(pip_t - t)))
            card = dict(kind="pip", file=pip[j]["file"], boxes=pip[j]["boxes"], pip_t=pip[j]["sim_t_s"])
        elif row["macro"]["active"]:
            card = dict(kind="macro", file=f"{row['frame']:05d}.png")
        main = row["main"]
        frames.append(dict(frame=row["frame"], tick=tick, t=round(t_frame, 2), phase=str(phase[tick]),
                           K=main["K"], T=main["T_world_cam"], width=main["width"], height=main["height"],
                           graph=graph_at(ev["graph"], t), ellipsoids=ells, status=status, tactile=tac,
                           event=event, card=card))
    con = ev["contact"]
    static = dict(sigma_scale=SIGMA_SCALE, vision=ev["vision"], reaim=ev["reaim"], contact=con,
                  insufficient=ev["insufficient"], tactile_clock_offset_s=TACTILE_CLOCK_OFFSET_S,
                  sigma_readout=dict(trace_vision=con["trace_vision"], trace_tactile=con["trace_tactile"],
                                     reduction=1 - con["trace_tactile"] / con["trace_vision"], t=con["t"]),
                  verified_t=ev["verified"], place_start=ev["place_start"],
                  sources=["trajectory_50hz.npz:tactile_json,phase", "trajectory_50hz_timeline.json",
                           "pip_frames_capture/manifest.jsonl", "frames.jsonl:K,T_world_cam (render camera)"])
    blob = json.dumps(dict(static=static, frames=frames))
    Path(out).write_text(blob)
    Path(str(out) + ".js").write_text("window.HUD = " + blob + ";\n")
    print(json.dumps(dict(frames=len(frames), card_pip=sum(f["card"] is not None and f["card"]["kind"] == "pip" for f in frames),
                          card_macro=sum(f["card"] is not None and f["card"]["kind"] == "macro" for f in frames),
                          events=dict(vision=ev["vision"]["t"], insufficient=ev["insufficient"]["t"], reaim=ev["reaim"]["t"],
                                      contact=con["t"], place=ev["place_start"], verified=ev["verified"]))))


def occluders(masks_dir, depth_dir, out_dir):
    from PIL import Image
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for depth_png in sorted(Path(depth_dir).glob("*.png")):
        frame = depth_png.stem
        mask = np.array(Image.open(Path(masks_dir) / f"robot_{frame}.png")) > 0
        mm = np.array(Image.open(depth_png)).astype(np.uint32)
        mm = np.where(mask, mm, 0)
        rgb = np.zeros(mm.shape + (3,), np.uint8)
        rgb[..., 0], rgb[..., 1] = mm >> 8, mm & 255
        Image.fromarray(rgb).save(out_dir / f"{frame}.png", optimize=False, compress_level=1)
        n += 1
    print(json.dumps(dict(occluders=n, out=str(out_dir))))


if __name__ == "__main__":
    mode, *rest = sys.argv[1:]
    {"data": main, "occluders": occluders}[mode](*rest)
