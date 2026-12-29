"""Associate successive world-frame RGB-D detections with a single tracked entity."""
import math
from pathlib import Path
from .state import Store, number, require, service, text


def point(reading):
    xyz = reading["centre_m"]
    require(len(xyz) == 3, "expected XYZ")
    for v in xyz:
        number(v, -math.inf)
    for key in ("revision", "tick", "pixels"):
        require(type(reading[key]) is int, "invalid detection metadata")
        number(reading[key], 0 if key == "tick" else 1)
    number(reading["face"], -math.inf)
    return xyz


class Device:
    def __init__(self, workspace):
        self.workspace = workspace
        self.patches = {}
        self.episode = Store(workspace, "belief/episode.json", "beliefs")
        self.tracks = {}
        self.validated = {}

    @service
    def localize(self, episode_id, entity, capture, tick, masks=None):
        """Acquire a surface from same-frame masks or track a bound patch on registered depth."""
        from .rgbd import frame_data, read_masks, surface
        state = self.episode.read()
        require(state.get("episode_id") == text(episode_id), "wrong episode")
        key = (episode_id, state["generation"], text(entity))
        old = self.patches.get(key, {})
        require(type(tick) is int and tick >= 0 and int(capture) > old.get("capture", -1)
                and tick >= old.get("tick", -1), "out of order capture")
        rgb, uv, xyz = frame_data(self.workspace, capture, tick)
        if masks is not None:
            for index, path in enumerate(masks):
                expected = Path(self.workspace) / "onboard" / f"{capture}-mask-{index}.png"
                require(Path(path).resolve() == expected.resolve() and not expected.is_symlink(),
                        "mask belongs to a different capture")
        prior = old.get("template")
        result = surface(rgb, uv, xyz, read_masks(masks, rgb.shape[:2]), prior)
        if result["status"] == "observed":
            # Keep the mask-derived reference size and appearance fixed between acquisitions.
            prior = result.copy() if masks is not None else dict(prior, centre=result["centre"])
        self.patches[key] = dict(capture=int(capture), tick=tick, template=prior)
        result.pop("appearance", None)
        return dict(result, tick=tick, capture=capture, source="sam3.detect" if masks is not None else "rgbd")

    @service
    def observe(self, episode_id, entity, observation, reference_revision, source_tick):
        """Check a single identified surface against its bound estimate. No actuation."""
        state = self.episode.read()
        require(state.get("episode_id") == text(episode_id), "wrong episode")
        current = next((b for b in state["beliefs"] if b["key"] == text(entity)), None)
        require(current and current.get("frame") == "world", "missing world estimate")
        ref = current["value"]
        require(ref["revision"] == reference_revision, "stale reference")
        xyz, origin = point(observation), point(ref)
        key = (episode_id, state["generation"], entity, reference_revision)
        prev = self.tracks.get(key, ref)
        tick = observation["tick"]
        require(tick > prev["tick"] and observation["revision"] > prev["revision"]
                and 0 <= source_tick - tick <= 5, "stale detection")
        self.validated.pop(key, None)
        shift = math.dist(xyz[:2], origin[:2])
        # A jump beyond the association gate needs a fresh identification.
        if shift > .70 or abs(xyz[2] - origin[2]) > .08:
            self.tracks.pop(key, None)
            return dict(status="unresolved")
        self.tracks[key] = observation
        if shift <= .10:
            return dict(status="unchanged")
        stable = (prev is not ref and 15 <= tick - prev["tick"] <= 25
                  and math.dist(prev["centre_m"][:2], origin[:2]) > .10
                  and math.dist(xyz, prev["centre_m"]) < .055)
        if stable:
            self.validated[key] = observation
        return dict(status="confirmed" if stable else "candidate", shift_m=shift,
                    observation=observation, reference_revision=reference_revision)

    @service
    def confirmed(self, episode_id, entity, reference_revision, tick):
        """Read only a recent, confirmed detection from this episode generation."""
        state = self.episode.read()
        require(state.get("episode_id") == episode_id, "wrong episode")
        observation = self.validated.get((episode_id, state["generation"], entity, reference_revision))
        require(observation and 0 <= tick - observation["tick"] <= 5, "unconfirmed or expired")
        return observation
