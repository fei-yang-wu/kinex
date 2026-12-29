"""Offline fixtures for registered masks, motion and evidence expiry. No model or robot required."""
import pytest

from experimental.devices import belief, geometry, perception

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")


def capture(root, seq, tick, col, *, color=(172, 61, 35), shift=0, extra=False, missing=False, hole=False):
    directory = root / "onboard"
    directory.mkdir(exist_ok=True)
    name = f"{seq:06d}"
    v, u = np.mgrid[:60, :130]
    rgb = np.full((*u.shape, 3), 112, np.uint8)
    mask = (abs(u-col) <= 10) & (abs(v-30) <= 10)
    if not missing:
        rgb[mask] = color
    if extra:
        rgb[(abs(u-22) <= 10) & (abs(v-30) <= 10)] = color
    if hole:
        valid = (abs(u-col) > 18) | (abs(v-30) > 18)
    else:
        valid = np.ones(u.shape, bool)
    xyz = np.stack([(u+shift)*.01, v*.01, np.full(u.shape, .8)], axis=-1)
    np.savez(directory / (name+".npz"), tick=tick, depth_m=valid.astype(float),
             surface_uv=np.stack([u,v], axis=-1)[valid], surface_xyz=xyz[valid])
    cv2.imwrite(str(directory / (name+".png")), rgb[:, :, ::-1])
    path = str(directory / (name+"-mask-0.png"))
    cv2.imwrite(path, mask.astype(np.uint8)*255)
    return dict(capture=name, tick=tick), [path]


@pytest.mark.parametrize("color", [(172, 61, 35), (76, 28, 211)])
def test_acquire_track_miss_recover_and_expire(tmp_path, color):
    b = belief.Device(tmp_path)
    b.reset_episode(0, "a")
    p = perception.Device(tmp_path)
    def update(seq, col, **kwargs):
        frame, masks = capture(tmp_path, seq, 10*seq, col, color=color, **kwargs)
        result = p.localize("a", "target", **frame, masks=masks if seq==1 else None)
        return b.update_track("a", "target", result, seq*.2, seq*.2+.8)
    first = update(1, 40)
    assert first["last_seen"]["centre"] == pytest.approx([.4,.30,.8])
    fixed = update(2, 35, shift=5)
    assert fixed["velocity_m_s"] == pytest.approx([0,0,0])
    move = update(3, 45, shift=5)
    assert move["velocity_m_s"] == pytest.approx([.5,0,0])
    missed = update(4, 50, missing=True)
    assert missed["last_seen"] == move["last_seen"] and not missed["expired"]
    assert missed["status"] == "missing" and missed["velocity_m_s"] is None
    assert update(5, 62, extra=True)["status"] == "ambiguous"
    recovered = update(6, 62)
    assert recovered["status"] == "observed" and recovered["velocity_m_s"] is None
    assert b.track("a", "target", 2.1)["expired"]
    assert b.inspect()["episode_revision"] == 1  # observations alone never revoke a motion reservation
    with pytest.raises(ValueError, match="out of order"):
        p.localize("a", "target", "000001", 10, masks=[])
    with pytest.raises(ValueError, match="out of order"):
        b.update_track("a", "target", move["last_seen"], .6, .8)
    b.reset_episode(1, "a")
    with pytest.raises(ValueError, match="generation"):
        b.track("a", "target", 2.1)
    assert p.localize("a", "target", "000006", 60)["status"] == "unbound"


def test_fresh_support_and_frame_identity(tmp_path):
    b = belief.Device(tmp_path)
    b.reset_episode(0, "a")
    g = geometry.Device(tmp_path)
    p = perception.Device(tmp_path)
    frame, masks = capture(tmp_path, 1, 20, 40)
    params = dict(episode_id="a", centre_m=[.4,.3,.8], radius_m=.05)
    assert g.support_under(**params, **frame)["verified"]
    with pytest.raises(ValueError, match="capture time"):
        g.support_under(**params, capture="000001", tick=25)
    with pytest.raises(ValueError, match="wrong episode"):
        p.localize("b", "target", **frame, masks=masks)
    assert p.localize("a", "target", **frame, masks=[])["status"] == "missing"
    hole, _ = capture(tmp_path, 2, 25, 40, hole=True)
    with pytest.raises(ValueError, match="different capture"):
        p.localize("a", "target", **hole, masks=masks)
    assert not g.support_under(**params, **hole)["verified"]
    assert g.snapshot()["revision"] == 0
