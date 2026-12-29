"""Shared validation and atomic, revision-checked device snapshots."""
from contextlib import contextmanager
import json
import math
from pathlib import Path


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def text(value):
    require(isinstance(value, str) and value.strip(), "expected nonblank text")
    return value


def strings(values):
    require(isinstance(values, list), "expected list of strings")
    return [text(item) for item in values]


def number(value, minimum=0):
    require(type(value) in (float, int) and math.isfinite(value) and value >= minimum,
            f"expected finite number >= {minimum}")
    return value


def fields(value, required, optional=""):
    require(isinstance(value, dict), "expected object")
    missing = set(required.split()) - value.keys()
    extra = value.keys() - set((required + " " + optional).split())
    require(not missing and not extra, f"missing {sorted(missing)}, unexpected {sorted(extra)}")
    return value.copy()


def lookup(rows, key, field="id"):
    for item in rows:
        if item[field] == key:
            return item
    raise ValueError(f"unknown {field} {key}")


def replace(rows, data, key="id"):
    rows[:] = [row for row in rows if row[key] != data[key]]
    rows.append(data)


def service(fn):
    """Only decorated methods are exposed as ROS services."""
    fn.is_service = True
    return fn


def services(cls):
    return {k: v for k, v in vars(cls).items() if getattr(v, "is_service", False)}


class Store:
    def __init__(self, workspace, path, collection=None):
        self.path = Path(workspace) / path
        self.collection = collection

    def read(self):
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"revision": 0, **({self.collection: []} if self.collection else {})}
        require(isinstance(state, dict) and type(state.get("revision")) is int
                and state["revision"] >= 0 and (not self.collection or isinstance(state.get(self.collection), list)),
                f"invalid {self.path.name}")
        return state

    @contextmanager
    def update(self, revision):
        """Fence concurrent writers before reading. Never delete another writer's lock."""
        require(type(revision) is int and revision >= 0, "invalid revision")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pending = self.path.with_suffix(".json.tmp")
        with pending.open("x", encoding="utf-8") as stream:
            try:
                current = self.read()
                require(current["revision"] == revision, "revision changed, reread before writing")
                yield current
                current["revision"] += 1
                json.dump(current, stream, allow_nan=False, indent=2)
                stream.write("\n")
                stream.flush()
                pending.replace(self.path)
            except BaseException:
                pending.unlink(missing_ok=True)
                raise


def context(workspace):
    """An intent is one task graph revision. Scene and episode changes also invalidate a plan."""
    graph = Store(workspace, "task-graph/graph.json", "nodes").read()
    scene = Store(workspace, "geometry/scene.json").read()
    beliefs = Store(workspace, "belief/episode.json", "beliefs").read()
    require(scene["revision"] and graph.get("task_id") == scene["episode_id"] == beliefs.get("episode_id")
            and scene["generation"] == beliefs.get("generation"), "missing or stale episode geometry")
    return dict(episode_id=scene["episode_id"], frame=scene["frame"], intent_revision=graph["revision"],
                scene_revision=scene["revision"], belief_revision=beliefs["revision"]), graph, scene
