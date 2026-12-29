"""Parity composite and contact check for the cinema preview (numpy + PIL).

SIMULATION-ONLY OFFLINE RENDERING.

  python report.py parity <build_dir> <ovrtx_agx.png> <out.png> <out.json>
      MuJoCo (dexterous.model()) and ovrtx side by side from the same camera,
      silhouette IoU and centroid offsets per group, contour overlays.
  python report.py contact <trajectory.npz> <build_dir> <shot> <out.json>
      Finger and palm penetration into the block's collision box at a shot's
      frame, from the MJCF visual meshes posed by the recorded body poses.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shots  # noqa: E402

GROUPS = ("robot", "palm", "fingers", "block", "stands")
LABEL = dict(robot="robot (all links)", palm="R_hand_base_link", fingers="right fingers",
             block="dex_object block", stands="stands + pad")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def metrics(a, b):
    inter, union = (a & b).sum(), (a | b).sum()
    out = dict(iou=round(float(inter / union), 4) if union else None, mujoco_px=int(a.sum()), ovrtx_px=int(b.sum()))
    if a.any() and b.any():
        ca, cb = np.argwhere(a).mean(0), np.argwhere(b).mean(0)
        out["centroid_offset_px"] = dict(dx=round(float(cb[1] - ca[1]), 3), dy=round(float(cb[0] - ca[0]), 3),
                                         norm=round(float(np.linalg.norm(cb - ca)), 3))
    return out


def edge(mask):
    m = mask.astype(bool)
    inner = m.copy()
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        inner &= np.roll(np.roll(m, dy, 0), dx, 1)
    return m & ~inner


def overlay(base, mj, ov):
    img = (np.asarray(base, np.float32) * .45).astype(np.uint8)
    e_mj, e_ov = edge(mj), edge(ov)
    img[e_mj] = (255, 60, 40)
    img[e_ov] = (40, 230, 255)
    img[e_mj & e_ov] = (255, 255, 255)
    return img


def parity(build, ovrtx_png, out_png, out_json):
    build = Path(build)
    mj = np.load(build / "parity_mujoco.npz")
    ov = np.load(build / "ovrtx_parity.npz")
    camera = json.loads(str(mj["camera"]))
    result = dict(camera=camera, note="silhouettes: MuJoCo segmentation vs ovrtx depth-AOV visibility passes",
                  groups={g: metrics(mj["mask_" + g], ov["mask_" + g]) for g in GROUPS})
    W, H = camera["resolution"]
    left = Image.fromarray(mj["rgb"])
    right = Image.open(ovrtx_png).convert("RGB")
    assert right.size == (W, H)
    # Contours: union of all groups on the ovrtx beauty, and a 3x crop on the hand.
    union_mj = np.any([mj["mask_" + g] for g in GROUPS], 0)
    union_ov = np.any([ov["mask_" + g] for g in GROUPS], 0)
    contour = Image.fromarray(overlay(right, union_mj, union_ov))
    hand_mj = mj["mask_palm"] | mj["mask_fingers"] | mj["mask_block"]
    hand_ov = ov["mask_palm"] | ov["mask_fingers"] | ov["mask_block"]
    ys, xs = np.nonzero(hand_mj | hand_ov)
    cy, cx = int(ys.mean()), int(xs.mean())
    ch, cw = H // 3, W // 3
    y0, x0 = int(np.clip(cy - ch // 2, 0, H - ch)), int(np.clip(cx - cw // 2, 0, W - cw))
    crop = overlay(right, hand_mj, hand_ov)[y0:y0 + ch, x0:x0 + cw]
    crop = Image.fromarray(crop).resize((W, H), Image.NEAREST)
    pad = 150
    canvas = Image.new("RGB", (2 * W, 2 * H + pad), (18, 18, 20))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (W, 0))
    canvas.paste(contour, (0, H))
    canvas.paste(crop, (W, H))
    draw = ImageDraw.Draw(canvas)
    big, small = ImageFont.truetype(FONT, 26), ImageFont.truetype(MONO, 21)
    for text, xy in ((f"MuJoCo  dexterous.model()   t = {camera['time_s']:.2f} s (frame {camera['frame']})", (16, 12)),
                     ("ovrtx 0.6 PathTracing 128 spp, AgX", (W + 16, 12)),
                     ("silhouette contours: MuJoCo red, ovrtx cyan, both white", (16, H + 12)),
                     (f"3x crop: palm + fingers + block (x {x0}-{x0 + cw}, y {y0}-{y0 + ch})", (W + 16, H + 12))):
        draw.text((xy[0] + 2, xy[1] + 2), text, font=big, fill=(0, 0, 0))
        draw.text(xy, text, font=big, fill=(255, 255, 255))
    y = 2 * H + 14
    draw.text((16, y), f"camera: eye {np.round(camera['eye'], 3).tolist()}  target {np.round(camera['target'], 3).tolist()}  "
              f"vertical FOV {camera['vertical_fov_deg']:.3f} deg  {W}x{H}", font=small, fill=(200, 200, 200))
    for i, g in enumerate(GROUPS):
        r = result["groups"][g]
        c = r.get("centroid_offset_px", {})
        draw.text((16 + (i % 3) * 850, y + 34 + (i // 3) * 34),
                  f"{LABEL[g]:<18} IoU {r['iou']:.4f}  centroid d {c.get('norm', float('nan')):.2f} px",
                  font=small, fill=(255, 255, 255))
    canvas.save(out_png)
    Path(out_json).write_text(json.dumps(result, indent=1))
    print(json.dumps({g: (r["iou"], r.get("centroid_offset_px", {}).get("norm")) for g, r in result["groups"].items()}))


def contact(trajectory_path, build, shot, out_json):
    trajectory = np.load(trajectory_path)
    world = np.load(Path(build) / "mujoco_world.npz")
    meta = json.loads(str(world["meta"]))
    cams = json.loads((Path(build) / "stage_summary.json").read_text())["cameras"]
    frame = cams[shot]["frame"]
    block = [g for g in meta["props"] if g["body"] == "dex_object"][0]
    half = np.array(block["size"])
    T_body = shots.pose(trajectory, frame, "dex_object")
    T_geom = np.eye(4)
    T_geom[:3, :3], T_geom[:3, 3] = shots.rotation(block["quat"]), block["pos"]
    to_box = np.linalg.inv(T_body @ T_geom)
    report = dict(shot=shot, frame=frame, time_s=float(trajectory["time_s"][frame]),
                  block_half_extents_m=half.tolist(), links={})
    worst = 0.0
    for name in meta["robot_bodies"]:
        if not (name.startswith("R_") or name == "right_wrist_yaw_link"):
            continue
        v = world[f"robotmesh_{name}"].astype(float)
        T = shots.pose(trajectory, frame, name)
        p = (v @ T[:3, :3].T + T[:3, 3]) @ to_box[:3, :3].T + to_box[:3, 3]
        inside = np.all(np.abs(p) < half, axis=1)
        depth = (half - np.abs(p[inside])).min(1) if inside.any() else np.zeros(0)
        gap = np.linalg.norm(np.maximum(np.abs(p) - half, 0), axis=1).min()
        report["links"][name] = dict(vertices_inside=int(inside.sum()),
                                     max_penetration_mm=round(float(depth.max() * 1e3), 3) if depth.size else 0.0,
                                     min_gap_mm=round(float(gap * 1e3), 3))
        worst = max(worst, report["links"][name]["max_penetration_mm"])
    report["max_penetration_mm"] = worst
    report["touching_links"] = [n for n, r in report["links"].items() if r["min_gap_mm"] < 1.0]
    report["note"] = ("MJCF visual meshes (identical to the rendered USD meshes, ICP residual 0) against the "
                      "block's collision box; the rendered block is the same box with 2.5 mm rounded edges, so "
                      "penetration into the rendered surface is never larger than reported here.")
    Path(out_json).write_text(json.dumps(report, indent=1))
    print(json.dumps(dict(max_penetration_mm=worst, touching=report["touching_links"])))




def mode_compare(compare_dir, out_png, out_json):
    """Side-by-side sheet of the film render-mode candidates with timing and VRAM."""
    from PIL import ImageDraw, ImageFont
    compare_dir = Path(compare_dir)
    stats = json.loads((compare_dir / "compare.json").read_text())
    cols = [("check_pt16b4", "Option 2  PathTracing  16 spp  4 bounces"),
            ("check_rtpt_4steps", "Option 1  Real-Time Path-Tracing  4 spp x 4 steps"),
            ("check_pt32b6", "Reference  PathTracing  32 spp  6 bounces"),
            ("check_rtpt_8steps", "Real-Time Path-Tracing  4 spp x 8 steps")]
    crops = dict(visor=(520, 0, 840, 240), hand=(760, 440, 1180, 720), edge=(330, 250, 650, 570))
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    W = 1920
    images = {k: Image.open(compare_dir / f"{k}.png").convert("RGB") for k, _ in cols}
    full_h = 540
    crop_w = W // 4
    crop_h = int(crop_w * 280 / 420)
    sheet = Image.new("RGB", (W, 60 + full_h + 3 * crop_h + 230), (14, 15, 17))
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 16), "hero_mid_grasp  1920x1080  AgX  no DLSS / frame generation  (t = 24.2 s)", font=font, fill=(235, 235, 235))
    for i, (k, _) in enumerate(cols[:2]):
        sheet.paste(images[k].resize((960, 540), Image.LANCZOS), (960 * i, 60))
        draw.text((960 * i + 12, 66), cols[i][1], font=font, fill=(255, 255, 255))
    y = 60 + full_h
    for name, box in crops.items():
        for i, (k, _) in enumerate(cols):
            sheet.paste(images[k].crop(box).resize((crop_w, crop_h), Image.LANCZOS), (crop_w * i, y))
        y += crop_h
    for i, (k, label) in enumerate(cols):
        s = stats[k]
        text = (f"{label}\n{s['mean_s']:.2f} s/frame (incl. GPU readback)\n"
                f"peak VRAM {s['peak_vram_process_mib']} MiB process, {s['peak_vram_gpu_total_mib']} MiB GPU")
        draw.multiline_text((crop_w * i + 12, y + 14), text, font=small, fill=(220, 220, 220), spacing=6)
    note = ("Crops, top to bottom: smoked visor, grasp hand, shoulder silhouette edge.  Real-Time Path-Tracing is sharper "
            "and has the cleaner visor reflection, but leaves ragged halos and a ghost\noutline where in-focus "
            "silhouettes meet the defocused background (shoulder, block's right edge).  PathTracing 16 spp / 4 bounces "
            "keeps those edges clean; residual grain\ncomes from denoiser blendFactor 0.15.  Chosen for the film: "
            "Option 2, PathTracing 16 spp, 4 bounces.")
    draw.multiline_text((12, y + 120), note, font=small, fill=(200, 200, 200), spacing=6)
    sheet.save(out_png)
    Path(out_json).write_text(json.dumps(dict(chosen="pt16b4", rendermode="PathTracing", spp=16, samples_per_iteration=16,
                                              max_bounces=4, denoiser="OptiX", blend_factor=.15, timings=stats,
                                              note=note.replace("\n", " ")), indent=1))
    print(json.dumps(dict(out=str(out_png), size=sheet.size)))


if __name__ == "__main__":
    mode, *rest = sys.argv[1:]
    {"parity": parity, "contact": contact, "mode_compare": mode_compare}[mode](*rest)
