"""Episode observations and versioned cross-scene priors."""
import time

from .state import Store, fields, lookup, number, replace, require, service, strings, text


class Device:
    def __init__(self, workspace):
        self.episode = Store(workspace, "belief/episode.json", "beliefs")
        self.tracks = Store(workspace, "belief/tracks.json")
        self.priors = Store(workspace, "belief/priors.json", "priors")

    @service
    def inspect(self):
        """Current revisions, unexpired observations and active prior summaries."""
        episode, active = self.episode.read(), self.query_priors()
        now = time.time()
        keys = ("id", "domain", "tags", "applies_when", "confidence", "version")
        return dict(episode_id=episode.get("episode_id"), episode_revision=episode["revision"],
                    priors_revision=active["revision"],
                    beliefs=[b for b in episode["beliefs"] if "ttl_s" not in b or now < b["stamp_s"] + b["ttl_s"]],
                    active_priors=[{k: p[k] for k in keys} for p in active["priors"]])

    @service
    def update_track(self, episode_id, entity, sample, capture_s, expires_s):
        """Update sensory evidence independently of the dispatched goal. Times use the capture clock."""
        episode = self.episode.read()
        require(episode.get("episode_id") == text(episode_id), "wrong episode")
        key = text(entity)
        require(number(expires_s) > number(capture_s), "invalid expiry")
        status = sample["status"]
        require(status in ("observed", "ambiguous", "missing", "unbound"), "invalid track status")
        with self.tracks.update(self.tracks.read()["revision"]) as state:
            if state.get("generation") != episode["generation"]:
                state.update(generation=episode["generation"], entities={})
            old = state["entities"].get(key, {})
            require(capture_s >= old.get("capture_s", -1) and
                    int(sample["capture"]) > int(old.get("capture", -1)), "out of order track")
            last = old.get("last_seen")
            velocity = None
            if status == "observed":
                xyz = sample["centre"]
                require(len(xyz) == 3, "bad position")
                for x in xyz:
                    number(x, -float("inf"))
                if last and last["stamp_s"] < capture_s < last["expires_s"] and old["status"] == "observed":
                    dt = capture_s - last["stamp_s"]
                    velocity = [(x-y)/dt for x, y in zip(xyz, last["centre"])]
                last = dict(sample, stamp_s=capture_s, expires_s=expires_s)
            state["entities"][key] = dict(status=status, capture=sample["capture"], capture_s=capture_s,
                                          last_seen=last, frame="world", velocity_m_s=velocity)
        return self.track(episode_id, entity, capture_s)

    @service
    def track(self, episode_id, entity, now_s):
        """Return the latest evidence and freshness. A miss never extends a measurement's lifetime."""
        episode, state = self.episode.read(), self.tracks.read()
        require(episode.get("episode_id") == text(episode_id)
                and state.get("generation") == episode["generation"], "wrong track generation")
        value = state["entities"][text(entity)]
        require(number(now_s) >= value["capture_s"], "time precedes capture")
        last = value["last_seen"]
        return dict(value, revision=state["revision"], expired=not last or now_s >= last["expires_s"])

    @service
    def query_priors(self, domain=None, tags=None, status="active"):
        """Filter transferable priors by domain, all tags and active/demoted status."""
        require(status in ("active", "demoted"), "invalid prior status")
        required = set(strings([] if tags is None else tags))
        state = self.priors.read()
        state["priors"] = [p for p in state["priors"] if p["status"] == status
                           and (domain is None or domain == p["domain"]) and required.issubset(p["tags"])]
        return state

    @service
    def upsert(self, belief, revision):
        """Replace a keyed observation with kind, value, source, Unix stamp_s, confidence and optional frame/ttl_s."""
        b = fields(belief, "key kind value source stamp_s confidence", "frame ttl_s")
        text(b["key"])
        text(b["source"])
        if "frame" in b:
            text(b["frame"])
        require(b["kind"] in ("env", "body", "physics"), "invalid belief kind")
        number(b["stamp_s"])
        require(number(b["confidence"]) <= 1, "invalid confidence")
        if "ttl_s" in b:
            require(number(b["ttl_s"]) > 0, "invalid TTL")
        with self.episode.update(revision) as state:
            replace(state["beliefs"], b, "key")
        return state

    @service
    def invalidate(self, revision, key=None, prefix=None):
        """Forget a key or all observation keys with a prefix."""
        require((key is None) != (prefix is None), "supply one selector")
        text(key if prefix is None else prefix)
        with self.episode.update(revision) as state:
            state["beliefs"] = [b for b in state["beliefs"] if
                                (b["key"] != key if prefix is None else not b["key"].startswith(prefix))]
        return state

    @service
    def reset_episode(self, revision, episode_id):
        """Begin an episode. Clear observations and invalidate previous geometry while keeping priors."""
        with self.episode.update(revision) as state:
            state.update(episode_id=text(episode_id), generation=revision + 1, beliefs=[])
        return state

    @service
    def save_prior(self, prior, revision):
        """Version a prior with id, domain, applies_when, prior_data, source_episodes and confidence."""
        p = fields(prior, "id domain applies_when prior_data source_episodes confidence", "tags notes")
        for key in ("id", "domain", "applies_when"):
            text(p[key])
        strings(p.setdefault("tags", []))
        require(isinstance(p.setdefault("notes", ""), str), "expected string notes")
        require(strings(p["source_episodes"]) and number(p["confidence"]) <= 1, "invalid source or confidence")
        with self.priors.update(revision) as state:
            version = next((r["version"] for r in state["priors"] if r["id"] == p["id"]), 0)
            replace(state["priors"], dict(p, version=version + 1, status="active"))
        return state

    @service
    def demote_prior(self, id, revision, demote_reason):
        """Retire a prior with evidence of contradiction."""
        with self.priors.update(revision) as state:
            lookup(state["priors"], id).update(status="demoted", demote_reason=text(demote_reason))
        return state
