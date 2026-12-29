"""Author the photoreal USD stage for the offline cinema preview (pxr only).

SIMULATION-ONLY OFFLINE RENDERING. Inputs: the recorded `trajectory_50hz.npz`,
`mujoco_world.npz` and `parity_mujoco.npz` from export_mujoco.py. Outputs in
<build_dir>:

  stage.usdc     World (robot reference, props, room, lights, cameras) and the
                 render products. ovrtx reads this file; pxr is not used at
                 render time.
  bindings.npz   For every robot link prim: the MJCF body (by name) that drives it and
                 the fixed link correction C, so that T_usd(t) = T_mj(t) @ C.
                 Prop body prims are driven directly by their MJCF body pose.

The robot meshes are matched to the MJCF visual meshes by ICP in each body
frame (the USD and MJCF meshes are the same files; the residual is printed).
That keeps the rendered robot exactly on the simulated geometry, including the
3 mm hand-mount offset between the two assets. USD links that the MJCF merged
into a parent (head, logo, sensors, hand cameras) follow their parent body
with their USD rest offset.

Run with the ImitationLab isaaclab env python (pxr, numpy, scipy):
  python stage.py <trajectory.npz> <build_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdRender, UsdShade, Vt
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shots  # noqa: E402

ROBOT_USD = "/home/fwu91/Documents/AgenticRobotics/agentic/upstream/RoboEnv/.cache/simple/data/robots/g1/g1_29dof_with_inspire_rev_1_0.usd"
VMAT = Path("/home/fwu91/Documents/AgenticRobotics/agentic/upstream/RoboEnv/.cache/simple/data/vMaterials_2/vMaterials_2")
HDRI = "/home/fwu91/Documents/AgenticRobotics/agentic/envs/roboenv/venv-simple/lib/python3.10/site-packages/isaacsim/extscache/omni.kit.widget.material_preview-1.0.16/data/domeLight/photo_studio_01_4k.hdr"
HDRI_MEAN = 0.740  # solid-angle weighted mean luminance of the file

# Room meshes left out: the skybox shell, the painted view behind the east
# window (the window opens onto the dome instead) and the south wall with
# everything mounted on it (its windows, frames, sills, rods and curtains: every
# mesh lying within 0.16 m of the wall line). The south side is the fixed open
# fourth wall; it never toggles between shots.
# room_054-056: the potted tree at the open south (fourth) wall, between the film camera and G1.
DROP_ROOM = {"room_100", "room_019", "room_054", "room_055", "room_056"}
OPEN_WALL_Y = .16
HIDDEN_LINKS = {"left_hand_camera_base_link", "right_hand_camera_base_link"}
FLOOR = "room_001"
CEILINGS = {"room_002", "room_099"}
EAST_WINDOW = ((1.9, 3.9), (0.6, 2.4))  # y span, z span at x = 7.9

# Physical light levels (nits = cd/m^2). The key is overcast daylight in the
# east window, in front of the robot (1500-4000 nits seen from inside). The
# dome is the sky through that window and the open side; the fill is the warm
# interior bounce from the open side.
WINDOW_NITS = 2600.0
WINDOW_KELVIN = 6200.0
SKY_NITS = 600.0
SKY_TINT = (1.0, 0.90, 0.78)
FILL_NITS = 40.0
FILL_KELVIN = 3600.0

SPP = (32, 64, 128)
SAMPLES_PER_ITERATION = 8
# Render modes compared for the film (all with DLSS-NR, frame generation, eco
# mode and auto exposure off). "Real-Time Path-Tracing" is the exact ovrtx 0.6
# token (allowedTokens: PathTracing, Real-Time Path-Tracing, Minimal).
MODES = {
    "pt32b6": dict(rendermode="PathTracing", spp=32, spi=8, bounces=6),
    "pt16b4": dict(rendermode="PathTracing", spp=16, spi=16, bounces=4),
    "rtpt": dict(rendermode="Real-Time Path-Tracing", rtpt_spp=4, bounces=6),
}


def usd_link(name):
    return {"R_hand_base_link": "right_hand_base_link", "L_hand_base_link": "left_hand_base_link"}.get(name, name)


def matrix(T):
    """Column-vector 4x4 to Gf (row vectors, translation in the last row)."""
    return Gf.Matrix4d(*np.asarray(T, float).T.ravel().tolist())


def from_gf(M):
    return np.array(M, float).T


def kabsch(a, b):
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ np.diag([1, 1, d]) @ u.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, cb - R @ ca
    return T


# ---------------------------------------------------------------- materials

def shader_material(stage, path, asset, identifier, inputs):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath(asset), "mdl")
    shader.SetSourceAssetSubIdentifier(identifier, "mdl")
    for name, (kind, value) in inputs.items():
        shader.CreateInput(name, kind).Set(value)
    out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for terminal in ("Surface", "Displacement", "Volume"):
        getattr(material, f"Create{terminal}Output")("mdl").ConnectToSource(out)
    return material


C3, F, B, A, F2 = (Sdf.ValueTypeNames.Color3f, Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Bool,
                   Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.Float2)


def surface(stage, path, **kw):
    """OmniSurface (layered, energy-conserving; no textures, so UV-free)."""
    names = dict(color=("diffuse_reflection_color", C3), diffuse_roughness=("diffuse_reflection_roughness", F),
                 metalness=("metalness", F), roughness=("specular_reflection_roughness", F),
                 specular=("specular_reflection_weight", F), ior=("specular_reflection_ior", F),
                 coat=("coat_weight", F), coat_roughness=("coat_roughness", F),
                 anisotropy=("specular_reflection_anisotropy", F), round_edges=("round_edges_radius", F),
                 sss=("subsurface_weight", F), sss_color=("subsurface_scattering_color", C3),
                 sss_scale=("subsurface_scale", F))
    inputs = {names[k][0]: (names[k][1], Gf.Vec3f(*v) if names[k][1] == C3 else v) for k, v in kw.items()}
    return shader_material(stage, path, "OmniSurface.mdl", "OmniSurface", inputs)


def vmaterial(stage, path, module, identifier, **inputs):
    return shader_material(stage, path, str(VMAT / module), identifier, inputs)


def materials(stage):
    looks = "/World/Looks"
    UsdGeom.Scope.Define(stage, looks)
    # Linear-sRGB albedos. Glazed white ceramic ~0.75; anodised charcoal
    # aluminium is a dark metal; elastomer is a dark rough dielectric.
    return dict(
        armor=surface(stage, f"{looks}/ArmorCeramicMatte", color=(.74, .71, .66), diffuse_roughness=.25,
                      roughness=.46, ior=1.5, coat=.12, coat_roughness=.32),
        # Dyed anodic oxide over aluminium: a dark, partly metallic satin finish.
        charcoal=surface(stage, f"{looks}/AnodizedCharcoal", color=(.04, .041, .045), metalness=.4,
                         roughness=.42, specular=.75),
        elastomer=surface(stage, f"{looks}/ElastomerDark", color=(.028, .028, .03), diffuse_roughness=.5,
                          roughness=.62, specular=.55, ior=1.45),
        coral=surface(stage, f"{looks}/CoralCeramicMatteGlaze", color=(.70, .15, .095), diffuse_roughness=.3,
                      roughness=.36, ior=1.52, coat=.35, coat_roughness=.24),
        silicone=surface(stage, f"{looks}/CyanSiliconeMatte", color=(.03, .40, .47), diffuse_roughness=.6,
                         roughness=.58, specular=.7, ior=1.41, sss=.08, sss_color=(.1, .6, .7), sss_scale=.002),
        # Satin oiled walnut rather than the default high-gloss lacquer.
        walnut=vmaterial(stage, f"{looks}/WalnutTabletop", "Wood/Wood_Tiles_Walnut.mdl", "Wood_Tiles_Walnut_Woodstrip",
                         tiles_base_roughness=(F, .22), base_roughness_range=(F, .35)),
        # Cast architectural concrete: albedo ~0.24 instead of the 0.48 default.
        concrete=vmaterial(stage, f"{looks}/ArchitecturalConcrete", "Concrete/Concrete_Wall_Even.mdl",
                           "Concrete_Wall_Even", diffuse_brightness=(F, .32)),
        floor=vmaterial(stage, f"{looks}/OakHardwoodFloor", "Wood/Wood_Tiles_Oak_Mountain.mdl",
                        "Wood_Tiles_Oak_Mountain_Woodstrip"),
    )


def textured(stage, path, texture, rgba):
    inputs = {"reflection_roughness_constant": (F, .62), "specular_level": (F, .35)}
    if texture:
        inputs["diffuse_texture"] = (A, Sdf.AssetPath(texture))
    else:
        inputs["diffuse_color_constant"] = (C3, Gf.Vec3f(*[float(c) ** 2.2 for c in rgba[:3]]))
    return shader_material(stage, path, "OmniPBR.mdl", "OmniPBR", inputs)


def bind(prim, material):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


# -------------------------------------------------------------------- props

def rounded_box(half, radius, n=10):
    """Quad mesh of a box with rounded edges and corners, inside the box
    envelope `half`, with per-face UVs in metres (1 UV unit = 1 m)."""
    half = np.asarray(half, float)
    radius = min(radius, .9 * half.min())
    core = half - radius
    points, normals, uvs, counts, indices = [], [], [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            u_axis, v_axis = [(1, 2), (2, 0), (0, 1)][axis]
            if sign < 0:
                u_axis, v_axis = v_axis, u_axis
            base = len(points)
            # Grid denser near the edges so the fillets stay smooth.
            t = np.concatenate([np.linspace(-1, -1 + .2, n // 2, endpoint=False), np.linspace(-.8, .8, n),
                                np.linspace(.8 + .2 / (n // 2), 1, n // 2)])
            for a in t:
                for b in t:
                    q = np.zeros(3)
                    q[axis] = sign * half[axis]
                    q[u_axis], q[v_axis] = a * half[u_axis], b * half[v_axis]
                    clamp = np.clip(q, -core, core)
                    direction = q - clamp
                    direction /= np.linalg.norm(direction)
                    p = clamp + radius * direction
                    points.append(p)
                    normals.append(direction)
                    uvs.append((p[u_axis], p[v_axis]))
            k = len(t)
            for i in range(k - 1):
                for j in range(k - 1):
                    counts.append(4)
                    indices.extend([base + i * k + j, base + (i + 1) * k + j, base + (i + 1) * k + j + 1,
                                    base + i * k + j + 1])
    return np.array(points), np.array(normals), np.array(uvs), counts, indices


def mesh(stage, path, points, normals, counts, indices, uv=None, normal_interp=UsdGeom.Tokens.vertex,
         double_sided=False):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray(list(map(int, counts))))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(list(map(int, indices))))
    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, np.float32)))
    m.SetNormalsInterpolation(normal_interp)
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateDoubleSidedAttr(double_sided)
    if uv is not None:
        st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, normal_interp)
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
    lo, hi = np.min(points, 0), np.max(points, 0)
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
    return m


def props(stage, world_meta, looks):
    """Each MJCF prop body becomes /World/Bodies/<body>, its geoms built at
    their collision size (rounded edges stay inside the envelope)."""
    UsdGeom.Scope.Define(stage, "/World/Bodies")
    paths = {}
    by_body = {}
    for geom in world_meta["props"]:
        by_body.setdefault(geom["body"], []).append(geom)
    for body, geoms in by_body.items():
        root = UsdGeom.Xform.Define(stage, f"/World/Bodies/{body}")
        paths[body] = str(root.GetPath())
        for k, geom in enumerate(geoms):
            assert geom["type"] == 6, f"{body}: only box geoms are expected"
            half = np.array(geom["size"])
            if body == "dex_object":
                kind, radius = "coral", .0025
            elif body == "target_pad":
                kind, radius = "silicone", .0015
            elif half[2] < .05:
                kind, radius = "walnut", .003
            else:
                kind, radius = "concrete", .004
            points, normals, uv, counts, indices = rounded_box(half, radius)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = shots.rotation(geom["quat"]), geom["pos"]
            points = points @ T[:3, :3].T + T[:3, 3]
            normals = normals @ T[:3, :3].T
            m = mesh(stage, f"{paths[body]}/{kind}_{k}", points, normals, counts, indices, uv)
            bind(m.GetPrim(), looks[kind])
    return paths


# --------------------------------------------------------------------- room

def room(stage, world, meta, looks, build):
    UsdGeom.Scope.Define(stage, "/World/Room")
    UsdGeom.Scope.Define(stage, "/World/Room/Looks")
    cache = {}
    kept, dropped = [], []
    for i, info in enumerate(meta["room"]):
        name = info["name"]
        points = world[f"room{i}_points"]
        if name in DROP_ROOM or (name not in CEILINGS | {FLOOR} and points[:, 1].max() < OPEN_WALL_Y):
            dropped.append(name)
            continue
        normals = world[f"room{i}_normals"]
        n = len(points)
        counts, indices = [3] * (n // 3), np.arange(n)
        if name == FLOOR:
            uv = points[:, :2]
            m = mesh(stage, f"/World/Room/{name}", points, normals, counts, indices, uv, double_sided=True)
            bind(m.GetPrim(), looks["floor"])
        else:
            uv = world[f"room{i}_uv"] if f"room{i}_uv" in world else None
            if uv is not None:
                uv = np.stack([uv[:, 0], 1 - uv[:, 1]], 1)  # MuJoCo v runs from the image top
            m = mesh(stage, f"/World/Room/{name}", points, normals, counts, indices, uv, double_sided=True)
            key = (info["texture"], tuple(np.round(info["rgba"], 3)))
            if key not in cache:
                cache[key] = textured(stage, f"/World/Room/Looks/m{len(cache):03d}", info["texture"], info["rgba"])
            bind(m.GetPrim(), cache[key])
        kept.append(name)
    return kept, dropped


# -------------------------------------------------------------------- robot

def robot(stage, world, meta, looks):
    """Reference the G1 + Inspire USD, hide collisions, rebind materials and
    compute each link's correction to its driving MJCF body."""
    root = "/World/Robot"
    prim = stage.DefinePrim(root, "Xform")
    prim.GetReferences().AddReference(ROBOT_USD)
    names = meta["robot_bodies"]
    cache = UsdGeom.XformCache()
    links, drivers, corrections, report = [], [], [], {}
    usd_names = {usd_link(n): n for n in names}

    def world_of(p):
        return from_gf(cache.GetLocalToWorldTransform(p))

    def points_in(link, prim_):
        L = world_of(link)
        out = []
        for x in Usd.PrimRange(prim_):
            if x.GetTypeName() == "Mesh":
                M = np.linalg.inv(L) @ world_of(x)
                p = np.array(x.GetAttribute("points").Get(), float)
                out.append(p @ M[:3, :3].T + M[:3, 3])
        return np.concatenate(out)

    rest = {}
    for i, name in enumerate(names):
        link = stage.GetPrimAtPath(f"{root}/{usd_link(name)}")
        assert link, name
        U = world_of(link)
        Mj = np.eye(4)
        Mj[:3, :3], Mj[:3, 3] = shots.rotation(world["rest_xquat"][i]), world["rest_xpos"][i]
        C = np.linalg.inv(Mj) @ U  # USD link frame expressed in the MJCF body frame at rest
        usd_points = points_in(link, link.GetChild("visuals"))
        mj_points = world[f"robotmesh_{name}"].astype(float)
        tree = cKDTree(mj_points)
        for _ in range(40):
            _, idx = tree.query(usd_points @ C[:3, :3].T + C[:3, 3])
            C = kabsch(usd_points, mj_points[idx])
        dist = tree.query(usd_points @ C[:3, :3].T + C[:3, 3])[0]
        report[name] = round(float(np.sqrt((dist ** 2).mean()) * 1e3), 4)
        links.append(f"{root}/{usd_link(name)}")
        drivers.append(i)
        corrections.append(C)
        rest[usd_link(name)] = (U, Mj, C)
    # Fixed USD links merged into a parent body in the MJCF.
    for joint in stage.GetPrimAtPath(f"{root}/joints").GetChildren():
        j = UsdPhysics.Joint(joint)
        b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if not b1 or b1[0].name in usd_names or not b0 or b0[0].name not in usd_names:
            continue
        assert joint.GetTypeName() == "PhysicsFixedJoint", joint.GetPath()
        parent = b0[0].name
        U_parent, _, C_parent = rest[parent]
        U_child = world_of(stage.GetPrimAtPath(f"{root}/{b1[0].name}"))
        links.append(f"{root}/{b1[0].name}")
        drivers.append(names.index(usd_names[parent]))
        corrections.append(C_parent @ np.linalg.inv(U_parent) @ U_child)
    # Collisions off; materials by role. The wrist camera brackets exist only
    # in the USD asset (the simulated MJCF has no such geometry), so they are
    # hidden rather than shown passing through whatever the hand touches.
    for link in stage.GetPrimAtPath(root).GetChildren():
        coll = link.GetChild("collisions")
        if coll:
            UsdGeom.Imageable(coll).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        if link.GetName() in HIDDEN_LINKS:
            UsdGeom.Imageable(link).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    tips = ("_intermediate", "_thumb_distal")
    counts = {}
    for x in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if x.GetTypeName() != "Mesh" or "/collisions/" in str(x.GetPath()):
            continue
        original = UsdShade.MaterialBindingAPI(x).ComputeBoundMaterial()[0]
        original = original.GetPath().name if original else ""
        link_name = str(x.GetPath()).split("/")[3]
        role = {"DefaultMaterial": "armor", "material_CAD1EE": "charcoal", "material_191919": "charcoal",
                "DefaultMaterial_0": "charcoal"}.get(original, "armor")
        for anc in (x.GetParent(), x.GetParent().GetParent()):
            rel = anc.GetRelationship("material:binding")
            if rel and rel.GetTargets():
                bind(anc, looks[role])
        bind(x, looks[role])
        counts[role] = counts.get(role, 0) + 1
        mesh_ = UsdGeom.Mesh(x)
        fv = np.array(mesh_.GetFaceVertexCountsAttr().Get())
        if (fv == 3).all() and mesh_.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying:
            normals = smooth_normals(np.array(mesh_.GetPointsAttr().Get(), float),
                                     np.array(mesh_.GetFaceVertexIndicesAttr().Get()))
            authored = np.array(mesh_.GetNormalsAttr().Get(), float)
            agree = (normals * authored).sum(1)
            if agree.mean() < 0:  # winding opposite to the authored normals
                normals, agree = -normals, -agree
            counts["normal_agreement_min_mean"] = min(counts.get("normal_agreement_min_mean", 1.0),
                                                      round(float(agree.mean()), 4))
            mesh_.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
            counts["smoothed_normals"] = counts.get("smoothed_normals", 0) + 1
        if original == "material_191919" and link_name.endswith(tips) and "thumb_intermediate" not in link_name:
            fingertip(stage, x, link_name, looks)
            counts["elastomer_tips"] = counts.get("elastomer_tips", 0) + 1
    return dict(links=links, drivers=np.array(drivers), corrections=np.array(corrections),
                icp_rms_mm=report, material_counts=counts)


def smooth_normals(points, indices, crease_deg=40.0, weld_m=1e-6):
    """Per-corner normals for an unwelded triangle soup (the robot STL meshes
    carry flat face normals): area-weighted average of the face normals that
    meet at the same welded position within the crease angle. Hard edges
    above the crease angle stay sharp."""
    P = points[indices].reshape(-1, 3, 3)
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area = np.linalg.norm(n, axis=1)
    unit = n / np.maximum(area, 1e-20)[:, None]
    corners = len(indices)
    face = np.arange(corners) // 3
    _, vid = np.unique(np.round(points[indices] / weld_m).astype(np.int64), axis=0, return_inverse=True)
    vid = vid.ravel()
    order = np.argsort(vid, kind="stable")
    sizes = np.bincount(vid)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    k = sizes[vid[order]]
    rep = np.repeat(np.arange(corners), k)
    within = np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k)
    j = order[np.repeat(starts[vid[order]], k) + within]
    i = order[rep]
    fi, fj = face[i], face[j]
    keep = (unit[fi] * unit[fj]).sum(1) > np.cos(np.radians(crease_deg))
    w = area[fj] * keep
    out = np.zeros((corners, 3))
    for axis in range(3):
        out[:, axis] = np.bincount(i, weights=w * unit[fj, axis], minlength=corners)
    norm = np.linalg.norm(out, axis=1)
    out = np.where(norm[:, None] > 0, out / np.maximum(norm, 1e-20)[:, None], unit[face])
    return out


def fingertip(stage, mesh_prim, link_name, looks):
    """Split the distal phalanx: faces past 55 % (thumb: 30 %) of the link's
    length from its joint get the elastomer; the rest stays charcoal."""
    m = UsdGeom.Mesh(mesh_prim)
    link = mesh_prim
    while link.GetParent().GetName() != "Robot":
        link = link.GetParent()
    cache = UsdGeom.XformCache()
    M = np.linalg.inv(from_gf(cache.GetLocalToWorldTransform(link))) @ from_gf(cache.GetLocalToWorldTransform(mesh_prim))
    p = np.array(m.GetPointsAttr().Get(), float) @ M[:3, :3].T + M[:3, 3]
    counts = np.array(m.GetFaceVertexCountsAttr().Get())
    idx = np.array(m.GetFaceVertexIndicesAttr().Get())
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    centroids = np.array([p[idx[s:s + c]].mean(0) for s, c in zip(starts, counts)])
    axis = p[np.argmax(np.linalg.norm(p, axis=1))]
    axis /= np.linalg.norm(axis)
    s = centroids @ axis
    cut = (.30 if "thumb" in link_name else .55) * s.max()
    tip = np.flatnonzero(s > cut)
    subset = UsdGeom.Subset.CreateGeomSubset(m, "elastomer_tip", UsdGeom.Tokens.face, Vt.IntArray(tip.tolist()),
                                             "materialBind")
    bind(subset.GetPrim(), looks["elastomer"])
    rest = np.setdiff1d(np.arange(len(counts)), tip)
    body = UsdGeom.Subset.CreateGeomSubset(m, "charcoal_body", UsdGeom.Tokens.face, Vt.IntArray(rest.tolist()),
                                           "materialBind")
    bind(body.GetPrim(), looks["charcoal"])
    UsdShade.MaterialBindingAPI(m.GetPrim()).SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)


# ------------------------------------------------------------------- lights

def lights(stage):
    UsdGeom.Scope.Define(stage, "/World/Lights")
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Sky")
    dome.CreateTextureFileAttr(Sdf.AssetPath(HDRI))
    dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    dome.CreateIntensityAttr(SKY_NITS / HDRI_MEAN)
    dome.CreateColorAttr(Gf.Vec3f(*SKY_TINT))
    (y0, y1), (z0, z1) = EAST_WINDOW
    key = UsdLux.RectLight.Define(stage, "/World/Lights/WindowKey")
    key.CreateWidthAttr(y1 - y0)
    key.CreateHeightAttr(z1 - z0)
    key.CreateIntensityAttr(WINDOW_NITS)
    key.CreateEnableColorTemperatureAttr(True)
    key.CreateColorTemperatureAttr(WINDOW_KELVIN)
    # A RectLight emits along its local -Z: aim it into the room (-X), just outside the glass line.
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = (0, -1, 0), (0, 0, 1), (1, 0, 0)
    T[:3, 3] = (8.12, (y0 + y1) / 2, (z0 + z1) / 2)
    UsdGeom.Xformable(key).AddTransformOp().Set(matrix(T))
    # Bounce fill: the warm interior bounce arriving through the open south side.
    fill = UsdLux.RectLight.Define(stage, "/World/Lights/BounceFill")
    fill.CreateWidthAttr(5.0)
    fill.CreateHeightAttr(2.4)
    fill.CreateIntensityAttr(FILL_NITS)
    fill.CreateEnableColorTemperatureAttr(True)
    fill.CreateColorTemperatureAttr(FILL_KELVIN)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = (1, 0, 0), (0, 0, 1), (0, -1, 0)
    T[:3, 3] = (4.2, -4.0, 1.35)
    UsdGeom.Xformable(fill).AddTransformOp().Set(matrix(T))
    for light in ("WindowKey", "BounceFill"):
        stage.GetPrimAtPath(f"/World/Lights/{light}").CreateAttribute(
            "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)


# ------------------------------------------------------- cameras + products

def camera(stage, name, T, focal_mm, fstop):
    """Pinhole projection; depth of field comes from the render product's
    omni:rtx:post:dof settings with the same lens (see product())."""
    exposure = shots.exposure(fstop)
    cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{name}")
    cam.CreateFocalLengthAttr(focal_mm)
    cam.CreateHorizontalApertureAttr(shots.GATE_MM[0])
    cam.CreateVerticalApertureAttr(shots.GATE_MM[1])
    cam.CreateClippingRangeAttr(Gf.Vec2f(.02, 60.))
    cam.CreateFStopAttr(0.0)
    prim = cam.GetPrim()
    prim.AddAppliedSchema("OmniRtxCameraExposureAPI_1")
    prim.CreateAttribute("exposure:fStop", F).Set(exposure["fstop"])
    prim.CreateAttribute("exposure:iso", F).Set(exposure["iso"])
    prim.CreateAttribute("exposure:time", F).Set(exposure["time"])
    prim.CreateAttribute("exposure:responsivity", F).Set(1.0)
    cam.AddTransformOp().Set(matrix(T))
    return str(prim.GetPath())


def product(stage, name, camera_path, resolution, spp, dof=None, vars_=("HdrColor", "depth")):
    """spp: samples per pixel for PathTracing with 6 bounces, or a MODES entry.
    dof: None for a pinhole image, else (focal_mm, fstop, subject_distance_m).
    ovrtx reads omni:rtx:post:dof:subjectDistance in scene units (metres here),
    focalLength in millimetres."""
    mode = spp if isinstance(spp, dict) else dict(rendermode="PathTracing", spp=spp,
                                                  spi=min(SAMPLES_PER_ITERATION, spp), bounces=6)
    p = UsdRender.Product.Define(stage, f"/Render/{name}")
    prim = p.GetPrim()
    for api in ("OmniRtxSettingsCommonAPI_1", "OmniRtxSettingsCommonAdvancedAPI_1", "OmniRtxSettingsPtAPI_1",
                "OmniRtxSettingsPtAdvancedAPI_1", "OmniRtxPostDofAPI_1", "OmniRtxDebugSettingsAPI_1"):
        prim.AddAppliedSchema(api)
    p.CreateCameraRel().SetTargets([camera_path])
    p.CreateResolutionAttr(Gf.Vec2i(*resolution))
    settings = {
        "omni:rtx:rendermode": (Sdf.ValueTypeNames.Token, mode["rendermode"]),
        "omni:rtx:pt:denoising:enabled": (B, True),
        "omni:rtx:pt:denoising:blendFactor": (F, .15),
        "omni:rtx:pt:denoising:optix:temporal": (B, False),
        "omni:rtx:rt:ecoMode:enabled": (B, False),
        "omni:rtx:autoExposure:enabled": (B, False),
        "omni:rtx:dlssnr:enabled": (B, False),
        "omni:rtx:dlss:frameGeneration": (B, False),
        "omni:rtx:waitForEvents": (Sdf.ValueTypeNames.TokenArray, ["AllLoadingFinished", "OnlyOnFirstRequest"]),
        "omni:rtx:lights:dome:baking:resolution": (Sdf.ValueTypeNames.Int, 4096),
        "omni:rtx:post:dof:enabled": (B, dof is not None),
    }
    if mode["rendermode"] == "PathTracing":
        settings.update({"omni:rtx:pt:samplesPerPixel": (Sdf.ValueTypeNames.UInt, mode["spp"]),
                         "omni:rtx:pt:samplesPerIteration": (Sdf.ValueTypeNames.Int, mode["spi"]),
                         "omni:rtx:pt:limits:maxBounces": (Sdf.ValueTypeNames.UInt, mode["bounces"])})
    else:
        settings.update({"omni:rtx:rtpt:spp": (Sdf.ValueTypeNames.Int, mode["rtpt_spp"]),
                         "omni:rtx:rtpt:maxBounces": (Sdf.ValueTypeNames.UInt, mode["bounces"]),
                         "omni:rtx:rt:accumulation:enabled": (B, True),
                         "omni:rtx:rt:accumulationLimit": (Sdf.ValueTypeNames.Int, 256)})
    if dof is not None:
        focal, fstop, distance = dof
        settings.update({"omni:rtx:post:dof:overrideEnabled": (B, True),
                         "omni:rtx:post:dof:focalLength": (F, float(focal)),
                         "omni:rtx:post:dof:fStop": (F, float(fstop)),
                         "omni:rtx:post:dof:subjectDistance": (F, float(distance))})
    for key, (kind, value) in settings.items():
        prim.CreateAttribute(key, kind).Set(value)
    p.CreateOrderedVarsRel().SetTargets([f"/Render/Vars/{v}" for v in vars_])
    return str(prim.GetPath())


def render_vars(stage):
    UsdGeom.Scope.Define(stage, "/Render/Vars")
    for name, source in (("HdrColor", "HdrColor"), ("depth", "DistanceToImagePlaneSD")):
        v = UsdRender.Var.Define(stage, f"/Render/Vars/{name}")
        v.CreateSourceNameAttr(source)


# --------------------------------------------------------------------- main

def build(trajectory_path, build_dir):
    build = Path(build_dir)
    trajectory = np.load(trajectory_path)
    world = np.load(build / "mujoco_world.npz")
    meta = json.loads(str(world["meta"]))
    parity = json.loads(str(np.load(build / "parity_mujoco.npz")["camera"]))
    stage = Usd.Stage.CreateNew(str(build / "stage.usdc"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    stage.GetRootLayer().customLayerData = {"note": "simulation-only offline cinema replay"}
    looks = materials(stage)
    rig = robot(stage, world, meta, looks)
    bodies = props(stage, meta, looks)
    kept, dropped = room(stage, world, meta, looks, build)
    lights(stage)
    UsdGeom.Scope.Define(stage, "/Render")
    render_vars(stage)
    UsdGeom.Scope.Define(stage, "/World/Cameras")
    cameras = {}
    # Parity: the exact MuJoCo GL camera frame and vertical FOV; no DoF.
    gl = parity["gl"]
    focal = shots.focal_for(parity["vertical_fov_deg"])
    cam = camera(stage, "parity", shots.from_frame(gl["pos"], gl["forward"], gl["up"]), focal, 2.8)
    gate_w = shots.GATE_MM[1] * parity["resolution"][0] / parity["resolution"][1]
    UsdGeom.Camera(stage.GetPrimAtPath(cam)).GetHorizontalApertureAttr().Set(gate_w)
    product(stage, "parity", cam, parity["resolution"], 128)
    product(stage, "parity_mask", cam, parity["resolution"], 1, vars_=("depth",))
    cameras["parity"] = dict(parity, focal_mm=focal, horizontal_aperture_mm=gate_w)
    for name, shot in shots.hero(trajectory).items():
        cam = camera(stage, name, shot["camera_to_world"], shot["focal_mm"], shot["fstop"])
        lens = (shot["focal_mm"], shot["fstop"], shot["focus_m"])
        product(stage, name, cam, shot["resolution"], 128, dof=lens)
        shot["exposure"] = shots.exposure(shot["fstop"])
        cameras[name] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in shot.items()}
    mid = cameras["hero_mid_grasp"]
    for key, mode in MODES.items():
        product(stage, f"check_{key}", "/World/Cameras/hero_mid_grasp", (1920, 1080), mode,
                dof=(mid["focal_mm"], mid["fstop"], mid["focus_m"]))
    # Film cameras: pose, focal length and focus are written per frame by render_film.py.
    for name, res, focal, fstop in (("film_main", (1920, 1080), 50.0, 2.8), ("film_macro", (640, 360), 100.0, 5.6)):
        cam = camera(stage, name, np.eye(4), focal, fstop)
        for key, mode in MODES.items():
            product(stage, f"{name}_{key}", cam, res, mode, dof=(focal, fstop, 3.0))
    wide = cameras["hero_wide"]
    for spp in SPP:
        product(stage, f"bench_{spp}", "/World/Cameras/hero_wide", (1920, 1080), spp,
                dof=(wide["focal_mm"], wide["fstop"], wide["focus_m"]))
    stage.GetRootLayer().Save()
    np.savez(build / "bindings.npz", links=np.array(rig["links"]),
             drivers=np.array([meta["robot_bodies"][i] for i in rig["drivers"]]),
             corrections=rig["corrections"], bodies=np.array(list(bodies)),
             body_paths=np.array(list(bodies.values())))
    summary = dict(robot_links=len(rig["links"]), mjcf_bodies=len(meta["robot_bodies"]),
                   icp_rms_mm_max=max(rig["icp_rms_mm"].values()), material_counts=rig["material_counts"],
                   hidden_links=sorted(HIDDEN_LINKS), modes=MODES, props=bodies, room_meshes=len(kept), dropped=dropped,
                   cameras=cameras)
    (build / "stage_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "cameras"}))


if __name__ == "__main__":
    build(*sys.argv[1:])
