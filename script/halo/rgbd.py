"""Colour components and metric surface geometry shared by the HALO showcase."""
import cv2
import numpy as np

COLORS = {"carry_box": (255, 160, 50), "target_pad": (60, 255, 250), "dex_object": (255, 96, 84)}
# OpenCV HSV bands, H in [0, 180). Red wraps through zero, so the coral
# dex_object (RGBA 0.92 0.20 0.16, rendered H 1-3, S 190-215) needs two
# bands. The bedroom rug and curtains render at H 9-12 and S 120-175.
BANDS = {"carry_box": [((6, 165, 135), (23, 255, 255))],
         "target_pad": [((85, 150, 140), (96, 255, 255))],
         "dex_object": [((0, 160, 100), (6, 255, 255)), ((166, 160, 100), (179, 255, 255))]}
# The landmarks of each showcase. A mode never looks for the other's object.
MODES = {"box": ("carry_box", "target_pad"), "dex": ("dex_object", "target_pad")}
# Known dex_object geometry: half-height, and the horizontal distance from the
# median of the visible side to the axis (cylinder radius 32 mm: 0.87 r;
# block half-extent 30 mm).
DEX_HALF_HEIGHT, DEX_DEPTH = .060, .030


def components(rgb, mode="box"):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    for key in MODES[mode]:
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in BANDS[key]:
            mask |= cv2.inRange(hsv, lo, hi)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            continue
        i = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        x, y, w, h, area = stats[i].tolist()
        if area >= 40:
            yield key, (x, y, w, h), labels == i


def annotate(rgb, key, rect):
    x, y, w, h = rect
    color = COLORS[key]
    cv2.rectangle(rgb, (x, y), (x+w-1, y+h-1), color, 3)
    cv2.putText(rgb, key, (x, max(18, y-6)), cv2.FONT_HERSHEY_SIMPLEX, .58, color, 2, cv2.LINE_AA)


def estimate(key, cloud, eye):
    # Remove depth discontinuities along the visible silhouette.
    center = np.median(cloud, axis=0)
    cloud = cloud[np.linalg.norm(cloud - center, axis=1) < .34]
    if len(cloud) < 40:
        return None
    if key == "target_pad":
        # Perspective oversamples the near edge. Take the median in equal
        # area cells on the horizontal pad instead of weighting by pixels.
        plane = cloud[np.abs(cloud[:, 2] - center[2]) < .03]
        if len(plane) < 40:
            return None
        cells = np.rint(plane[:, :2] / .015)
        _, indices = np.unique(cells, axis=0, return_index=True)
        surface = plane[indices]
        result = np.median(surface, axis=0)
        result[2] = np.median(plane[:, 2]) - .002
    elif key == "dex_object":
        # The head sees the top face and the near side. The top face gives
        # the height; the side, one ray offset short of the axis, the centre.
        top = np.median(cloud[cloud[:, 2] > np.percentile(cloud[:, 2], 90) - .012, 2])
        side = cloud[cloud[:, 2] < top - .015]
        if len(side) < 40:
            return None
        result = np.median(side, axis=0)
        direction = result[:2] - eye[:2]
        result[:2] += DEX_DEPTH * direction / np.linalg.norm(direction)
        result[2] = top - DEX_HALF_HEIGHT
        surface = side
    else:
        # G1 sees the front face and the top. The median of the near
        # vertical face is one half-width short of the box centre.
        top = np.percentile(cloud[:, 2], 85)
        face = cloud[cloud[:, 2] < top - .035]
        if len(face) < 40:
            return None
        result = np.median(face, axis=0)
        direction = result[:2] - eye[:2]
        result[:2] += .12 * direction / np.linalg.norm(direction)
        # Use both silhouette edges to remove lateral perspective bias in the
        # front-facing, axis-aligned HALO fixtures.
        result[1] = np.percentile(cloud[:, 1], [4, 96]).mean()
        result[2] = top - .10
        surface = cloud
    cov = np.cov(surface.T) / len(surface)
    return result, cov + np.eye(3) * .006**2
