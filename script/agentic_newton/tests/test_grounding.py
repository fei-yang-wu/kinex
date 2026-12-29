"""Normalised [0..1000] points and boxes -> 3D via depth, intrinsics and FK; grounders; BeliefGraph fusion."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

import grounding as G
from helpers import K, frame, scene
from kinex_lib import BeliefGraph, ObjectBelief
from robots import G1, VEGA
from sensors import Intrinsics, RGBDFrame, look_optical, matrix_to_quat, pose_matrix, quat_to_matrix


def plane_frame(K_, T, z_plane):
    """A synthetic depth image of the horizontal plane z = z_plane seen by camera T."""
    rays = K_.rays()
    dirs = rays @ T[:3, :3].T
    with np.errstate(divide="ignore"):
        t = (z_plane - T[2, 3]) / dirs[..., 2]
    depth = np.where(t > 0, t, 0.).astype(np.float32)
    return RGBDFrame("camera_head", 1., np.zeros((K_.height, K_.width, 3), np.uint8), depth, K_, T)


def test_normalised_pixel_round_trip_and_bounds():
    for k in (G1.cameras["camera_head"], VEGA.cameras["camera_head"], K):
        u, v = G.normalized_to_pixel(500, 500, k)
        assert u == pytest.approx(k.width / 2 - .5) and v == pytest.approx(k.height / 2 - .5)
        y, x = G.pixel_to_normalized(*G.normalized_to_pixel(123.4, 876.5, k), k)
        assert (y, x) == pytest.approx((123.4, 876.5))
    for bad in ([10, 10, 5, 20], [0, 0, 1001, 10], [1, 2, 3]):
        with pytest.raises(ValueError):
            G.check_box(bad)
    with pytest.raises(ValueError):
        G.check_point([-1, 3])


@pytest.mark.parametrize("spec", [G1, VEGA])
def test_point_backprojection_hits_the_plane_exactly(spec):
    """Every normalised point of a camera looking at a known plane back-projects onto that plane, at the
    world position the ray predicts (both robots' intrinsics and pixel conventions)."""
    k = spec.cameras["camera_head"]
    T = look_optical(np.array([.3, -.2, 1.4]), np.array([1.6, .4, .7]))
    f = plane_frame(k, T, .71)
    rng = np.random.default_rng(0)
    tested = 0
    for y, x in rng.uniform(100, 900, (40, 2)):
        u, v = G.normalized_to_pixel(y, x, k)
        if not 0 < f.depth[int(v), int(u)] < 4.:        # beyond the depth sensor's range
            continue
        tested += 1
        xyz, cov = G.backproject_point(f, [y, x], window=0)
        assert xyz[2] == pytest.approx(.71, abs=1e-6)      # inverse-depth interpolation is exact on a plane
        u, v = G.normalized_to_pixel(y, x, k)
        ray = T[:3, :3] @ np.array([(u + k.pixel_offset - k.cx) / k.fx, (v + k.pixel_offset - k.cy) / k.fy, 1.])
        expected = T[:3, 3] + ray * (.71 - T[2, 3]) / ray[2]
        assert np.linalg.norm(xyz - expected) < 1e-6
        assert np.all(np.linalg.eigvalsh(cov) > 0)
    assert tested >= 10


def test_projection_inverts_backprojection_with_fk_pose_from_quaternion():
    T = look_optical(np.array([0., 0., 1.25]), np.array([2., .5, .4]))
    q = matrix_to_quat(T[:3, :3])
    assert np.allclose(quat_to_matrix(q), T[:3, :3])
    T2 = pose_matrix(T[:3, 3], q)
    k = G1.cameras["camera_head"]
    p_world = np.array([2.1, .3, .8])
    cam = np.linalg.inv(T2) @ np.r_[p_world, 1]
    u, v, z = k.project(cam[:3])
    back = T2[:3, :3] @ k.unproject(u, v, z) + T2[:3, 3]
    assert np.allclose(back, p_world)


def test_covariance_grows_with_depth_and_pixel_error():
    k = G1.cameras["camera_head"]
    T = look_optical(np.zeros(3) + [0, 0, 1.2], np.array([3., 0., 1.2]))
    f = plane_frame(k, T, -10.)
    near = G.pixel_covariance(f, 320, 200, 1., 1.5, G.DepthModel())
    far = G.pixel_covariance(f, 320, 200, 4., 1.5, G.DepthModel())
    loose = G.pixel_covariance(f, 320, 200, 1., 8., G.DepthModel())
    assert np.trace(far) > np.trace(near) and np.trace(loose) > np.trace(near)
    assert np.allclose(near, near.T)


def test_box_backprojection_of_a_rendered_block_matches_its_geometry():
    """Offline grounder box on a rendered red block: the visible-surface centre plus the known half depth
    along the ray lies within 2 cm of the block centre; the covariance is consistent (Mahalanobis < 3)."""
    prims = scene()
    k = Intrinsics.from_fov(320, 200, 68., .5)
    f = frame(prims, eye=(1.4, -.3, 1.25), target=(2.5, 0., .8), K_=k)
    detections = G.OfflineGrounder().detect(f, "red block")
    assert detections and detections[0].label == "red block"
    xyz, cov, n = G.localize(f, detections[0], along_ray_m=.03)
    truth = prims[1].centre
    error = xyz - truth
    assert n >= 20 and np.linalg.norm(error) < .02
    assert error @ np.linalg.solve(cov + np.eye(3) * 1e-6, error) < 9.
    # Without the mask the depth-band foreground gives the same surface.
    loose = G.backproject_box(f, detections[0].box, along_ray_m=.03)
    assert np.linalg.norm(loose[0] - truth) < .03


def test_offline_grounder_is_deterministic_and_colour_specific():
    f = frame(scene() + [], eye=(1.4, 0., 1.25), target=(2.5, 0., .8), K_=Intrinsics.from_fov(320, 200, 68., .5))
    g = G.OfflineGrounder()
    a, b = g.detect(f, "red block"), g.detect(f, "red block")
    assert [d.box for d in a] == [d.box for d in b] and len(a) == 1
    assert g.detect(f, "blue cylinder") == [] and g.detect(f, "something") == []


def test_palette_hues_after_agx_are_distinct():
    hues = sorted(G.HUES.values())
    gaps = np.diff(hues + [hues[0] + 360.])
    assert gaps.min() > 15.


def test_belief_fusion_adds_fuses_and_resets_a_moved_target():
    graph = BeliefGraph()
    cov = np.eye(3) * .01 ** 2
    assert G.observe(graph, ObjectBelief, "pad", [1., 0., .75], cov, 1.)["action"] == "add"
    assert G.observe(graph, ObjectBelief, "pad", [1.01, 0., .75], cov, 1.1)["action"] == "fuse"
    assert np.trace(graph["pad"].pos_cov_3x3) < np.trace(cov)
    assert graph["pad"].pos_mean[0] == pytest.approx(1.005, abs=1e-4)
    assert G.observe(graph, ObjectBelief, "pad", [1.6, 0., .75], cov, 1.2, reset_after_m=.15)["action"] == "reset"
    assert graph["pad"].pos_mean[0] == pytest.approx(1.6)
    # A frame older than the last fix is still fused at the next representable time (two cameras, one tick).
    assert G.observe(graph, ObjectBelief, "pad", [1.6, 0., .75], cov, 1.2)["action"] == "fuse"


def test_parse_detections_tolerates_fences_and_wrappers():
    text = '```json\n{"objects": [{"label": "red block", "box_2d": [100, 200, 300, 400]}]}\n```'
    d, = G.parse_detections(text)
    assert d.box == [100, 200, 300, 400] and d.point == [200, 300] and d.label == "red block" and not d.truncated
    d_trunc, = G.parse_detections('[{"label": "teal mat", "box_2d": [728, 0, 763, 19], "truncated": true}]')
    assert d_trunc.truncated is True
    with pytest.raises(ValueError):
        G.parse_detections('[{"box_2d": [400, 200, 300, 400]}]')


def test_vlm_grounder_codex_provider_with_mock_subprocess(monkeypatch):
    import asyncio
    import subprocess
    from pathlib import Path
    seen = []

    def fake_run(cmd, capture_output=True, text=True, timeout=45.):
        seen.append(cmd)
        out_path = Path(cmd[cmd.index("-o") + 1])
        img_path = Path(cmd[cmd.index("-i") + 1])
        assert img_path.is_file() and img_path.read_bytes().startswith(b"\x89PNG")
        out_path.write_text('[{"label": "teal mat", "box_2d": [728, 0, 763, 19], "point": [745, 9], "truncated": true}]')
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    g = G.VLMGrounder(provider="codex", model="gpt-6.3-astra", reasoning_effort="low", codex_bin="/usr/bin/codex")
    f = frame(scene(), eye=(1.4, 0., 1.25), target=(2.5, 0., .8))
    det = asyncio.run(g.ground(f, "teal mat"))
    assert len(det) == 1 and det[0].truncated is True and g.calls == 1 and g.errors == 0
    cmd = seen[0]
    assert "-m" in cmd and cmd[cmd.index("-m") + 1] == "gpt-6.3-astra"
    assert 'model_reasoning_effort="low"' in cmd

    def bad_run(cmd, **kw):
        Path(cmd[cmd.index("-o") + 1]).write_text("not json")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", bad_run)
    assert asyncio.run(g.ground(f, "teal mat")) == [] and g.errors == 1


class _Stub(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.seen.append((self.path, dict(self.headers), body))
        answer = json.dumps([{"label": "red block", "box_2d": [380, 450, 520, 560], "point": [450, 505]}])
        if "generateContent" in self.path:
            reply = {"candidates": [{"content": {"parts": [{"text": answer}]}}]}
        elif self.path == "/v1/chat/completions":
            reply = {"choices": [{"message": {"content": answer}}]}
        else:
            reply = {"message": {"content": answer}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture()
def stub():
    server = HTTPServer(("127.0.0.1", 0), _Stub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _Stub.seen = []
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.mark.parametrize("provider,key", [("gemini", "GEMINI_API_KEY"), ("openai", "OPENAI_API_KEY"), ("ollama", None)])
def test_vlm_adapters_against_a_local_stub(stub, provider, key):
    env = {"AGENTIC_VLM_PROVIDER": provider, "AGENTIC_VLM_BASE_URL": stub}
    if key:
        env[key] = "test-key"
    g = G.VLMGrounder(env=env)
    f = frame(scene(), eye=(1.4, 0., 1.25), target=(2.5, 0., .8))
    import asyncio
    detections = asyncio.run(g.ground(f, "red block"))
    assert detections[0].box == [380, 450, 520, 560] and detections[0].sigma_px > 1
    path, headers, body = _Stub.seen[-1]
    headers = {k.lower(): v for k, v in headers.items()}
    image = json.dumps(body)
    assert "iVBORw0KGgo" in image          # a PNG travelled
    if provider == "gemini":
        assert path.endswith(":generateContent") and headers["x-goog-api-key"] == "test-key"
    elif provider == "openai":
        assert headers["authorization"] == "Bearer test-key" and body["model"]
    else:
        assert path == "/api/chat" and body["stream"] is False


def test_vlm_adapter_requires_a_key_except_for_ollama():
    with pytest.raises(ValueError):
        G.VLMGrounder(env={"AGENTIC_VLM_PROVIDER": "gemini"})
    with pytest.raises(ValueError):
        G.VLMGrounder(env={"AGENTIC_VLM_PROVIDER": "unknown"})
    assert G.VLMGrounder(env={"AGENTIC_VLM_PROVIDER": "ollama"}).base_url.startswith("http://127.0.0.1")


def test_png_encoder_round_trip():
    import zlib
    rgb = (np.arange(4 * 5 * 3) % 256).astype(np.uint8).reshape(4, 5, 3)
    png = G.encode_png(rgb)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    start = png.index(b"IDAT") + 4
    length = int.from_bytes(png[start - 8:start - 4], "big")
    raw = zlib.decompress(png[start:start + length])
    rows = [raw[i * 16 + 1:(i + 1) * 16] for i in range(4)]
    assert b"".join(rows) == rgb.tobytes()


def test_upright_geometry_gives_the_axis_at_mid_height_and_the_table_top():
    """The native g1 pick contract: xyz = the object's axis at mid-height, surface_z = its support."""
    from grounding import Detection, facing, upright_geometry
    from helpers import frame
    from synthetic import Box, Cylinder
    K = Intrinsics.from_fov(320, 200, 68., pixel_offset=.5)
    table_top, h, r = .75, .12, .035
    prims = [Box("table", [2.0, .1, table_top / 2], [.4, .6, table_top / 2], (.55, .45, .35), "table"),
             Cylinder("obj", [1.9, .05], table_top, table_top + h, r, (.92, .80, .12), "object")]
    f = frame(prims, eye=(.9, .0, 1.25), target=(1.9, .05, .8), K_=K)
    mask = np.zeros(f.depth.shape, bool)
    pts = f.points()
    mask[np.linalg.norm(pts[..., :2] - [1.9, .05], axis=-1) < r + .003] = True
    mask &= pts[..., 2] > table_top + .004
    g = upright_geometry(f, Detection("yellow cylinder", box=[0, 0, 1000, 1000], mask=mask))
    assert abs(g["surface_z"] - table_top) < .01
    assert abs(g["height_m"] - h) < .015
    assert np.linalg.norm(np.subtract(g["grasp"], [1.9, .05, table_top + h / 2])) < .025
    # facing: the table's edge axis nearest the approach bearing (the table is axis-aligned)
    assert g["table_yaw"] is not None
    assert abs(np.angle(np.exp(1j * (facing(g["table_yaw"], .2) - 0.)))) < np.radians(3)
