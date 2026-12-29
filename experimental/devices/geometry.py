"""Revisioned local geometry in metres. Only submit observed bounded regions with explicit obstacles."""
from .spatial import angle, box, evaluate, xy
from .state import Store, number, require, service, text


class Device:
    def __init__(self, workspace):
        self.workspace = workspace
        self.store = Store(workspace, "geometry/scene.json")
        self.episode = Store(workspace, "belief/episode.json", "beliefs")

    @service
    def snapshot(self):
        """Return the current scene and its revision. Revision zero has no geometry."""
        return self.store.read()

    @service
    def observe(self, episode_id, frame, stamp_s, observed, obstacles, revision):
        """Replace a measured local region. observed and each named obstacle are {min_m,max_m} XYZ boxes."""
        box(observed)
        require(isinstance(obstacles, dict), "expected obstacle ID to box mapping")
        for key, bounds in obstacles.items():
            text(key)
            box(bounds)
        return self._publish(episode_id, frame, stamp_s, revision, observed=observed, obstacles=obstacles)

    @service
    def observe_ground(self, episode_id, frame, stamp_s, revision, base_xy_m, yaw_rad, cell_m, occupied_xy_m):
        """Publish odometry and occupied depth-cell centres for planar planning. Unseen space is unresolved."""
        require(number(cell_m) > 0 and isinstance(occupied_xy_m, list), "invalid ground observations")
        return self._publish(episode_id, frame, stamp_s, revision, scope="ground_returns",
                             base_xy_m=xy(base_xy_m), yaw_rad=angle(yaw_rad), cell_m=cell_m,
                             occupied_xy_m=[xy(p) for p in occupied_xy_m])

    @service
    def support_under(self, episode_id, capture, tick, centre_m, radius_m):
        """Check measured horizontal returns around a proposed contact, without replacing the active scene."""
        import numpy as np
        from .rgbd import frame_data
        from .spatial import xyz
        require(self.episode.read().get("episode_id") == text(episode_id), "wrong episode")
        require(0 < number(radius_m) <= .25, "invalid support radius")
        _, _, points = frame_data(self.workspace, capture, tick)
        delta = points - xyz(centre_m)
        distance = np.linalg.norm(delta[:, :2], axis=1)
        ring = delta[(distance > radius_m) & (distance < radius_m + .065) & (np.abs(delta[:, 2]) <= .015)]
        sectors = (ring[:, 0] > 0).astype(int) + 2 * (ring[:, 1] > 0)
        covered = int(np.sum(np.bincount(sectors, minlength=4) >= 5))
        return dict(verified=covered >= 3 and len(ring) >= 40, sectors=covered, points=len(ring), tick=tick)

    @service
    def observe_support(self, episode_id, frame, stamp_s, revision, centre_m, radius_m):
        """Publish a local support-plane estimate for vertical clearance checks only. No free-space claim."""
        from .spatial import xyz
        require(number(radius_m) > 0, "invalid local radius")
        return self._publish(episode_id, frame, stamp_s, revision, scope="support_clearance",
                             centre_m=xyz(centre_m), radius_m=radius_m)

    def _publish(self, episode_id, frame, stamp_s, revision, **data):
        episode = self.episode.read()
        require(episode.get("episode_id") == text(episode_id), "begin this episode in belief first")
        with self.store.update(revision) as scene:
            if scene.get("generation") == episode["generation"]:
                require(scene["frame"] == frame and number(stamp_s) > scene["stamp_s"], "stale or changed frame")
            scene.clear()
            scene.update(revision=revision, episode_id=episode_id, generation=episode["generation"],
                         frame=text(frame), stamp_s=number(stamp_s), **data)
        return scene

    @service
    def collision(self, revision, points_m, half_extents_m):
        """Sweep a fixed XYZ envelope along every segment. Outside the observed region is unknown."""
        scene = self.snapshot()
        require(type(revision) is int and revision and revision == scene["revision"]
                and scene["generation"] == self.episode.read().get("generation"), "missing or stale geometry")
        return evaluate(scene, points_m, half_extents_m)
