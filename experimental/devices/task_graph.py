"""Agent-authored dependency graphs with evidence and transitive invalidation."""
from graphlib import TopologicalSorter

from .state import Store, fields, lookup, require, service, strings, text


def check_patch(change):
    if "status" in change:
        require(change["status"] in ("pending", "ready", "running", "blocked", "failed"), "invalid status")
    for key in ("preconditions", "invariants"):
        if key in change:
            strings(change[key])
    if "habit_id" in change:
        text(change["habit_id"])
    if "note" in change:
        require(isinstance(change["note"], str), "expected text note")


def stale(nodes, roots):
    affected = set(roots)
    for node_id in TopologicalSorter({n["id"]: n["depends_on"] for n in nodes}).static_order():
        node = lookup(nodes, node_id)
        if node_id in affected or affected.intersection(node["depends_on"]):
            affected.add(node_id)
            node.pop("evidence", None)
            node["status"] = "stale"


def snapshot(state):
    done = {n["id"] for n in state["nodes"] if n["status"] == "done"}
    ready = [n["id"] for n in state["nodes"] if n["status"] in ("pending", "ready", "blocked")
             and done.issuperset(n["depends_on"])]
    return dict(state, ready_nodes=ready)


class Device:
    def __init__(self, workspace):
        self.graph = Store(workspace, "task-graph/graph.json", "nodes")

    @service
    def inspect(self):
        """Return the graph and dependency-ready IDs. Check physical preconditions separately."""
        return snapshot(self.graph.read())

    @service
    def save(self, graph, revision):
        """Replace graph with nodes containing unique id, title, expected_evidence and optional depends_on."""
        graph = fields(graph, "nodes", "task_id objective")
        for key in ("task_id", "objective"):
            if key in graph:
                text(graph[key])
        require(isinstance(graph["nodes"], list), "expected node list")
        nodes, dependencies = [], {}
        with self.graph.update(revision) as state:
            same_task = all(graph.get(k) == state.get(k) for k in ("task_id", "objective"))
            for item in graph["nodes"]:
                n = fields(item, "id title expected_evidence",
                           "depends_on preconditions invariants habit_id note status evidence parameters")
                if "parameters" in n:
                    require(isinstance(n["parameters"], dict), "expected subgoal parameters")
                key = text(n["id"])
                text(n["title"])
                text(n["expected_evidence"])
                require(key not in dependencies, "duplicate node ID")
                dependencies[key] = strings(n.setdefault("depends_on", []))
                n.setdefault("invariants", [])
                n.setdefault("preconditions", [])
                if n.setdefault("status", "pending") in ("done", "stale"):
                    require(same_task and n in state["nodes"], "use device transitions")
                else:
                    require("evidence" not in n, "use record_evidence")
                    check_patch(n)
                nodes.append(n)
            ids = set(dependencies)
            require(all(ids.issuperset(d) for d in dependencies.values()), "unknown dependency")
            TopologicalSorter(dependencies).prepare()
            done = {n["id"] for n in nodes if n["status"] == "done"}
            require(all(done.issuperset(dependencies[k]) for k in done), "missing completed dependency")
            state.clear()
            state.update(graph, nodes=nodes, revision=revision)
        return snapshot(state)

    @service
    def reset(self, revision):
        """Clear the current task and its evidence."""
        return self.save({"nodes": []}, revision)

    @service
    def update_node(self, node_id, revision, **change):
        """Change status, note, habit_id, preconditions or invariants. Reopening invalidates dependents."""
        fields(change, "", "status note habit_id preconditions invariants")
        require(change, "empty patch")
        check_patch(change)
        with self.graph.update(revision) as state:
            node = lookup(state["nodes"], node_id)
            if node["status"] == "done" and any(k != "note" and v != node.get(k) for k, v in change.items()):
                stale(state["nodes"], [node_id])
            node.update(change)
        return snapshot(state)

    @service
    def record_evidence(self, node_id, evidence, revision):
        """Mark a node done using nonempty observed evidence after its dependencies complete."""
        if isinstance(evidence, dict):
            require(evidence, "expected nonempty evidence")
        else:
            text(evidence)
        with self.graph.update(revision) as state:
            node = lookup(state["nodes"], node_id)
            require(node["status"] in ("pending", "ready", "running"), "reopen the node before recording evidence")
            done = {n["id"] for n in state["nodes"] if n["status"] == "done"}
            require(done.issuperset(node["depends_on"]), "complete dependencies first")
            node.update(status="done", evidence=evidence)
        return snapshot(state)

    @service
    def invalidate(self, revision, node_id=None, precondition=None):
        """Invalidate one ID or nodes containing a precondition substring and their descendants."""
        require((node_id is None) != (precondition is None), "supply one selector")
        with self.graph.update(revision) as state:
            nodes = state["nodes"]
            if node_id is not None:
                roots = [lookup(nodes, node_id)["id"]]
            else:
                text(precondition)
                roots = [n["id"] for n in nodes if any(precondition in p for p in n["preconditions"])]
            require(roots, "no matching precondition")
            stale(nodes, roots)
        return snapshot(state)
