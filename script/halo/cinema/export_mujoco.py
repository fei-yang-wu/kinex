"""MuJoCo side of the offline cinema pipeline (run in the kinex-sim HALO env).

SIMULATION-ONLY OFFLINE RENDERING. Reads a recorded `trajectory_50hz.npz`
and the compiled HALO model it came from:

  world   <trajectory.npz> <out_dir>
      Writes `mujoco_world.npz`: the room's visual meshes in world
      coordinates with their textures (as PNG), every prop collision geom in
      its body frame, the robot's rest kinematics (all joints zero, pelvis at
      the origin) and the robot's visual mesh vertices in each body frame,
      for matching USD link frames.

  parity  <trajectory.npz> <out.npz>
      Renders the parity frame of shots.parity() from its eye / target /
      vertical FOV and stores RGB, per-group silhouettes (robot, palm,
      fingers, block, stands) and the exact GL camera frame.

  film_masks <trajectory.npz> <frames.jsonl> <out_dir>
      For every film frame, a 1-bit PNG silhouette of the robot's visual
      meshes seen from the main film camera (eye, target, focal length of
      frames.jsonl). The HUD combines it with the ovrtx depth AOV so that
      only G1's hand, fingers and body occlude the belief ellipsoid.
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from kinex_sim_halo.backend import HaloSim

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shots  # noqa: E402

ROBOT_ROOT = "pelvis"
PROPS = ("source_stand", "target_stand", "target_pad", "dex_object")


def load(path):
    data = np.load(path)
    task = str(data["task"]).replace("_", "-")
    sim = HaloSim()
    sim.reset("halo/" + task, int(data["seed"]))
    m = sim.env.m
    names = [m.body(i).name for i in range(m.nbody)]
    assert names == list(data["body_names"]), "trajectory and model bodies differ"
    plain = json.dumps(sim.env.layout, default=lambda v: v.tolist() if hasattr(v, "tolist") else v)
    assert json.loads(str(data["layout_json"])) == json.loads(plain), "layout differs"
    return sim, data


def robot_bodies(m):
    root = m.body(ROBOT_ROOT).id
    return [i for i in range(m.nbody) if m.body_rootid[i] == root]


def mesh_arrays(m, mesh):
    """Unwelded triangles: per corner position, normal and texture coordinate."""
    f0, nf = m.mesh_faceadr[mesh], m.mesh_facenum[mesh]
    v0, n0 = m.mesh_vertadr[mesh], m.mesh_normaladr[mesh]
    faces = m.mesh_face[f0:f0 + nf]
    points = m.mesh_vert[v0 + faces].reshape(-1, 3)
    normals = m.mesh_normal[n0 + m.mesh_facenormal[f0:f0 + nf]].reshape(-1, 3)
    uv = None
    if m.mesh_texcoordnum[mesh]:
        t0 = m.mesh_texcoordadr[mesh]
        uv = m.mesh_texcoord[t0 + m.mesh_facetexcoord[f0:f0 + nf]].reshape(-1, 2)
    return points, normals, uv


def texture_png(m, tex, folder):
    path = folder / f"tex_{tex:03d}.png"
    if not path.exists():
        w, h, c = m.tex_width[tex], m.tex_height[tex], m.tex_nchannel[tex]
        pixels = m.tex_data[m.tex_adr[tex]:m.tex_adr[tex] + w * h * c].reshape(h, w, c)
        Image.fromarray(pixels[..., :3]).save(path)
    return path


def world(trajectory, out):
    sim, data = load(trajectory)
    m, d = sim.env.m, sim.env.d
    out = Path(out)
    textures = out / "textures"
    textures.mkdir(parents=True, exist_ok=True)
    d.qpos[:] = data["qpos"][0]
    mujoco.mj_forward(m, d)
    np.testing.assert_allclose(d.xpos, data["xpos"][0], atol=1e-6)
    rows = {}
    room = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] not in (2, 4):
            continue
        points, normals, uv = mesh_arrays(m, m.geom_dataid[g])
        rotation = d.geom_xmat[g].reshape(3, 3)
        material = m.geom_matid[g]
        tex = int(m.mat_texid[material][mujoco.mjtTextureRole.mjTEXROLE_RGB]) if material >= 0 else -1
        room.append(dict(name=f"room_{g:03d}", group=int(m.geom_group[g]),
                         points=points @ rotation.T + d.geom_xpos[g], normals=normals @ rotation.T, uv=uv,
                         rgba=(m.mat_rgba[material] if material >= 0 else m.geom_rgba[g]).tolist(),
                         texture=str(texture_png(m, tex, textures)) if tex >= 0 else None))
    for i, mesh in enumerate(room):
        for key in ("points", "normals", "uv"):
            if mesh[key] is not None:
                rows[f"room{i}_{key}"] = mesh[key].astype(np.float32)
    props = []
    for name in PROPS:
        body = m.body(name).id
        for g in np.flatnonzero(m.geom_bodyid == body):
            props.append(dict(body=name, type=int(m.geom_type[g]), size=m.geom_size[g].tolist(),
                              pos=m.geom_pos[g].tolist(), quat=m.geom_quat[g].tolist(), rgba=m.geom_rgba[g].tolist()))
    # Robot rest kinematics: every joint at zero, pelvis frame at the origin.
    rest = mujoco.MjData(m)
    rest.qpos[:] = 0
    rest.qpos[3] = 1
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.body_rootid[m.jnt_bodyid[j]] != m.body(ROBOT_ROOT).id:
            rest.qpos[m.jnt_qposadr[j] + 3] = 1
    mujoco.mj_kinematics(m, rest)
    robot = robot_bodies(m)
    # Robot visual meshes (group 1) in their body frames, for USD link alignment.
    for b in robot:
        parts = []
        for g in np.flatnonzero((m.geom_bodyid == b) & (m.geom_group == 1) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)):
            mesh = m.geom_dataid[g]
            vert = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
            rotation = np.zeros(9)
            mujoco.mju_quat2Mat(rotation, m.geom_quat[g])
            parts.append(vert @ rotation.reshape(3, 3).T + m.geom_pos[g])
        if parts:
            rows[f"robotmesh_{m.body(b).name}"] = np.concatenate(parts).astype(np.float32)
    meta = dict(room=[{k: v for k, v in r.items() if k not in ("points", "normals", "uv")} for r in room],
                props=props, robot_bodies=[m.body(i).name for i in robot])
    np.savez_compressed(out / "mujoco_world.npz", meta=json.dumps(meta), rest_xpos=rest.xpos[robot],
                        rest_xquat=rest.xquat[robot], **rows)
    print(json.dumps(dict(room_meshes=len(room), props=len(props), robot_bodies=len(robot),
                          textures=len(list(textures.iterdir())))))


def parity(trajectory, out):
    """Render the parity frame chosen in shots.parity() and store the camera it used."""
    sim, data = load(trajectory)
    m, d = sim.env.m, sim.env.d
    cam = shots.parity(data)
    frame = cam["frame"]
    width, height = cam["resolution"]
    m.vis.global_.offwidth, m.vis.global_.offheight = max(width, 1920), max(height, 1080)
    m.vis.global_.fovy = cam["vertical_fov_deg"]
    m.vis.quality.offsamples = 0  # no multisampling: segmentation ids stay exact at edges
    robot = set(robot_bodies(m))
    # Compare only the robot's visual meshes (group 1): park its collision
    # proxies (group 0 meshes, feet spheres and cylinders) in hidden group 5.
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in robot and m.geom_group[g] != 1:
            m.geom_group[g] = 5
    d.qpos[:] = data["qpos"][frame]
    mujoco.mj_forward(m, d)
    eye, target = np.asarray(cam["eye"]), np.asarray(cam["target"])
    view = target - eye
    free = mujoco.MjvCamera()
    free.type = mujoco.mjtCamera.mjCAMERA_FREE
    free.lookat[:] = target
    free.distance = float(np.linalg.norm(view))
    free.azimuth = float(np.degrees(np.arctan2(view[1], view[0])))
    free.elevation = float(np.degrees(np.arcsin(view[2] / np.linalg.norm(view))))
    renderer = mujoco.Renderer(m, height, width)
    option = mujoco.MjvOption()
    option.geomgroup[5] = 0
    renderer.update_scene(d, free, option)
    # Mono rendering uses the average of the two stereo eyes (each offset by ipd / 2).
    gl = mujoco.mjv_averageCamera(renderer.scene.camera[0], renderer.scene.camera[1])
    gl_frame = dict(pos=np.array(gl.pos).tolist(), forward=np.array(gl.forward).tolist(), up=np.array(gl.up).tolist())
    rgb = renderer.render().copy()
    # Silhouettes without the room (groups 2-5 hidden).
    option.geomgroup[2:] = 0
    renderer.update_scene(d, free, option)
    renderer.enable_segmentation_rendering()
    seg = renderer.render().copy()
    renderer.disable_segmentation_rendering()
    geom = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
    body = np.where(geom >= 0, m.geom_bodyid[np.clip(geom, 0, None)], -1)
    palm = m.body("R_hand_base_link").id
    fingers = {i for i in robot if m.body(i).name.startswith("R_") and i != palm}
    groups = dict(robot=np.isin(body, list(robot)), palm=body == palm, fingers=np.isin(body, list(fingers)),
                  block=body == m.body("dex_object").id,
                  stands=np.isin(body, [m.body(n).id for n in ("source_stand", "target_stand", "target_pad")]))
    prop_groups = {n: sorted({int(m.geom_group[g]) for g in np.flatnonzero(m.geom_bodyid == m.body(n).id)})
                   for n in PROPS}
    camera = dict(frame=frame, time_s=float(data["time_s"][frame]), resolution=[width, height],
                  vertical_fov_deg=cam["vertical_fov_deg"], eye=eye.tolist(), target=target.tolist(), gl=gl_frame)
    np.savez_compressed(out, rgb=rgb, camera=json.dumps(camera), **{"mask_" + k: v for k, v in groups.items()})
    renderer.close()
    print(json.dumps(dict(camera=camera, prop_geom_groups=prop_groups, **{k: int(v.sum()) for k, v in groups.items()})))


def free_camera(eye, target):
    view = np.asarray(target) - np.asarray(eye)
    free = mujoco.MjvCamera()
    free.type = mujoco.mjtCamera.mjCAMERA_FREE
    free.lookat[:] = target
    free.distance = float(np.linalg.norm(view))
    free.azimuth = float(np.degrees(np.arctan2(view[1], view[0])))
    free.elevation = float(np.degrees(np.arcsin(view[2] / np.linalg.norm(view))))
    return free


def film_masks(trajectory, frames_jsonl, out_dir):
    """Robot silhouettes for the HUD occluder, one PNG per film frame."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sim, data = load(trajectory)
    m, d = sim.env.m, sim.env.d
    rows = [json.loads(line) for line in Path(frames_jsonl).read_text().splitlines()]
    width, height = rows[0]["main"]["width"], rows[0]["main"]["height"]
    m.vis.global_.offwidth, m.vis.global_.offheight = width, height
    m.vis.quality.offsamples = 0
    robot = np.array(robot_bodies(m))
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in robot and m.geom_group[g] != 1:
            m.geom_group[g] = 5
    renderer = mujoco.Renderer(m, height, width)
    option = mujoco.MjvOption()
    option.geomgroup[2:] = 0  # robot visual meshes (group 1) and props (group 0) only
    renderer.enable_segmentation_rendering()
    worst = 0.0
    for row in rows:
        main = row["main"]
        m.vis.global_.fovy = float(shots.vertical_fov(main["focal_mm"]))
        d.qpos[:] = data["qpos"][row["tick"]]
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, free_camera(main["eye"], main["target"]), option)
        gl = mujoco.mjv_averageCamera(renderer.scene.camera[0], renderer.scene.camera[1])
        worst = max(worst, float(np.linalg.norm(np.array(gl.pos) - main["eye"])))
        seg = renderer.render()
        geom = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
        body = np.where(geom >= 0, m.geom_bodyid[np.clip(geom, 0, None)], -1)
        Image.fromarray(np.isin(body, robot)).save(out_dir / f"robot_{row['frame']:05d}.png", optimize=True)
    renderer.close()
    print(json.dumps(dict(frames=len(rows), out=str(out_dir), max_gl_eye_offset_m=worst)))


if __name__ == "__main__":
    mode, *rest = sys.argv[1:]
    if mode == "world":
        world(*rest)
    elif mode == "parity":
        parity(*rest)
    elif mode == "film_masks":
        film_masks(*rest)
    else:
        raise SystemExit(__doc__)
