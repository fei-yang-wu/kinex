"""Conservative 3D sweep of an axis-aligned envelope through observed free space."""
import math

from .state import fields, number, require, text


def angle(value):
    return math.remainder(number(value, -math.inf), 2 * math.pi)


def xy(values):
    require(isinstance(values, list) and len(values) == 2, "expected XY metres")
    return [number(x, -math.inf) for x in values]


def ground_clearance(scene, start, end, radius):
    """Signed clearance of a translated disc to occupied grid cells, including both ends.

    Circumscribe each cell with a disc. A turn sweeps the same circular footprint.
    Missing observations give no positive clearance evidence.
    """
    dx, dy = end[0] - start[0], end[1] - start[1]
    length2 = dx * dx + dy * dy
    margin = radius + scene["cell_m"] / math.sqrt(2)
    closest = None
    for x, y in scene["occupied_xy_m"]:
        x, y = x - start[0], y - start[1]
        t = min(1., max(0., (x * dx + y * dy) / length2)) if length2 else 0.
        distance = math.hypot(x - t * dx, y - t * dy) - margin
        if closest is None or distance < closest:
            closest = distance
    return closest


def separating_translation(scene, start, end, radius):
    """Permit departure from an inherited margin only if every overlap strictly recedes.

    For a constant-heading translation the squared distance to each centre
    is convex. Its initial derivative must be positive for all overlapping
    cells. Never cross another inflated cell or end inside the margin.
    """
    cell_radius = scene["cell_m"] / math.sqrt(2)
    margin = radius + cell_radius
    dx, dy = end[0] - start[0], end[1] - start[1]
    if dx == dy == 0:
        return False
    overlap = False
    for cx, cy in scene["occupied_xy_m"]:
        x, y = cx - start[0], cy - start[1]
        dot = dx * x + dy * y
        distance = math.hypot(x, y)
        if distance <= margin:
            if distance <= cell_radius or dot >= 0 or math.hypot(x - dx, y - dy) <= margin:
                return False
            overlap = True
        else:
            t = min(1., max(0., dot / (dx * dx + dy * dy)))
            if math.hypot(x - t * dx, y - t * dy) <= margin:
                return False
    return overlap


def xyz(values):
    require(isinstance(values, list) and len(values) == 3, "expected XYZ metres")
    return [number(x, -math.inf) for x in values]


def box(value):
    fields(value, "min_m max_m")
    lo, hi = xyz(value["min_m"]), xyz(value["max_m"])
    require(all(a < b for a, b in zip(lo, hi)), "empty box")
    return lo, hi


def intersects(start, end, radii, bounds):
    """Clip a centre segment against the obstacle expanded by the moving half extents."""
    lower, upper = 0., 1.
    lo, hi = box(bounds)
    for a, b, r, left, right in zip(start, end, radii, lo, hi):
        if a == b:
            if a < left - r or a > right + r:
                return False
            continue
        t1, t2 = (left - r - a) / (b - a), (right + r - a) / (b - a)
        lower, upper = max(lower, min(t1, t2)), min(upper, max(t1, t2))
        if lower > upper:
            return False
    return True


def evaluate(scene, points_m, half_extents_m):
    """Check every segment. The caller bounds rotation, robot, payload and uncertainty in the envelope."""
    require(scene.get("scope") != "ground_returns", "ground returns cannot certify a volume")
    require(isinstance(points_m, list) and len(points_m) >= 2, "need at least two waypoints")
    points = [xyz(p) for p in points_m]
    radii = xyz(half_extents_m)
    require(min(radii) > 0, "expected positive half extents")
    if scene.get("scope") == "support_clearance":
        # A straight segment attains its lowest height at an endpoint. The disk is convex.
        centre = scene["centre_m"]
        unknown = any(math.dist(p[:2], centre[:2]) + math.hypot(*radii[:2]) > scene["radius_m"]
                      for p in points)
        margins = [p[2] - radii[2] - centre[2] for p in points]
        hits = [dict(segment=i, obstacle="support") for i in range(len(points)-1)
                if min(margins[i:i+2]) <= 0]
        return dict(scope="support_clearance", min_clearance_m=min(margins),
                    feasible=not hits and not unknown, collisions=hits, unknown=unknown,
                    distance_m=sum(math.dist(a, b) for a, b in zip(points, points[1:])))
    lo, hi = box(scene["observed"])
    unknown = any(x - r < a or x + r > b for point in points for x, r, a, b in zip(point, radii, lo, hi))
    hits = []
    length = 0.
    for i, (start, end) in enumerate(zip(points, points[1:])):
        length += math.dist(start, end)
        for key, obstacle in scene["obstacles"].items():
            if intersects(start, end, radii, obstacle):
                hits.append({"segment": i, "obstacle": text(key)})
    return dict(feasible=not hits and not unknown, collisions=hits, unknown=unknown, distance_m=length)
