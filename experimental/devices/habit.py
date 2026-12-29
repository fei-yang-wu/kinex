"""Versioned workflows, applicability, evidence and promotion. Never execute entries here."""
import re

from .state import Store, fields, lookup, number, replace, require, service, strings, text


class Device:
    def __init__(self, workspace):
        self.registry = Store(workspace, "habit/registry.json", "habits")
        self.outcomes = Store(workspace, "habit/outcomes.json", "outcomes")

    @service
    def inspect(self):
        """List workflow summaries, registry_revision and outcomes_revision."""
        registry = self.registry.read()
        keys = ("id", "name", "domain", "tags", "applies_when", "required_capabilities", "version",
                "status", "demote_reason")
        return dict(registry_revision=registry["revision"], outcomes_revision=self.outcomes.read()["revision"],
                    habits=[{k: h[k] for k in keys if k in h} for h in registry["habits"]])

    @service
    def match(self, domain=None, tags=None, available_capabilities=None, include_candidates=False):
        """Retrieve active workflows matching all tags and available capabilities. Candidates are opt-in."""
        require(type(include_candidates) is bool, "expected boolean")
        available = None if available_capabilities is None else set(strings(available_capabilities))
        tags = set(strings([] if tags is None else tags))
        registry = self.registry.read()
        matches = [h for h in registry["habits"]
                   if (h["status"] == "active" or (include_candidates and h["status"] == "candidate"))
                   and (domain is None or h["domain"] == domain) and tags.issubset(h["tags"])
                   and (available is None or available.issuperset(h["required_capabilities"]))]
        return dict(registry_revision=registry["revision"], habits=matches)

    @service
    def register(self, habit, registry_revision):
        """Register a candidate with id, name, domain, applies_when, entry and source_episodes."""
        h = fields(habit, "id name domain applies_when entry source_episodes", "guards notes tags required_capabilities")
        for key in ("id", "name", "domain", "applies_when"):
            text(h[key])
        entry = text(h["entry"])
        if entry == "kinex.lib" or entry.startswith("kinex.lib."):
            require(re.fullmatch(r"kinex\.lib(?:\.[A-Za-z_][A-Za-z_0-9]*)+", entry), "invalid library entry")
        else:
            parts = entry.removeprefix(".kinex/").split("/")
            require(not re.search(r"[\\:\x00-\x1f]", entry) and entry == entry.strip() and
                    not {"", ".", ".."}.intersection(parts) and entry != ".kinex", "invalid relative path")
        require(strings(h["source_episodes"]), "expected at least one source episode")
        strings(h.setdefault("tags", []))
        strings(h.setdefault("required_capabilities", []))
        require(isinstance(h.setdefault("notes", ""), str), "expected string notes")
        require(isinstance(h.setdefault("guards", []), list), "expected guard list")
        for guard in h["guards"]:
            if not isinstance(guard, dict):
                text(guard)
        with self.registry.update(registry_revision) as state:
            version = next((item["version"] for item in state["habits"] if item["id"] == h["id"]), 0)
            replace(state["habits"], dict(h, version=version + 1, status="candidate"))
        return state

    @service
    def record_outcome(self, outcome, outcomes_revision):
        """Record success, failed or surprise for an exact habit version and episode."""
        o = fields(outcome, "habit_id version episode_id outcome held_out stamp_s", "surprise_reason")
        text(o["episode_id"])
        number(o["stamp_s"])
        if "surprise_reason" in o:
            text(o["surprise_reason"])
        require(type(o["held_out"]) is bool and o["outcome"] in ("success", "failed", "surprise"),
                "invalid outcome")
        with self.outcomes.update(outcomes_revision) as state:
            h = lookup(self.registry.read()["habits"], o["habit_id"])
            require(type(o["version"]) is int and 0 < o["version"] <= h["version"], "unknown habit version")
            if o["version"] == h["version"] and o["held_out"]:
                require(o["episode_id"] not in h["source_episodes"], "source episode is not held out")
            state["outcomes"].append(o)
        return state

    @service
    def promote(self, id, registry_revision):
        """Activate a candidate only after a held-out success for that version."""
        with self.registry.update(registry_revision) as state:
            h = lookup(state["habits"], id)
            require(h["status"] == "candidate", "only candidates can be promoted")
            require(any(o["held_out"] and o["outcome"] == "success" and o["habit_id"] == id and
                        o["version"] == h["version"] and o["episode_id"] not in h["source_episodes"]
                        for o in self.outcomes.read()["outcomes"]), "held-out success required")
            h["status"] = "active"
        return state

    @service
    def demote(self, id, demote_reason, registry_revision):
        """Retire a workflow with a reason."""
        with self.registry.update(registry_revision) as state:
            lookup(state["habits"], id).update(status="demoted", demote_reason=text(demote_reason))
        return state
