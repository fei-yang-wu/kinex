"""Episode-scoped Kinex services for the fresh agent. No prior or habit operations."""
import asyncio
import math
from pathlib import Path
import shutil
import time

from kinex import args, device, finish


async def run(r):
    async def call(name, **kwargs):
        target, method = name.split(".")
        return await device(target).service(method)(**kwargs)

    stage, episode = r["stage"], r["episode"]
    state = await call("belief.inspect")
    if state["episode_id"] is None and stage == "sense":
        assert not state["beliefs"] and not state["active_priors"] and not state["episode_revision"]
        await call("belief.reset_episode", episode_id=episode, revision=0)
        state = await call("belief.inspect")
    assert state["episode_id"] == episode and state["priors_revision"] == 0
    revision = state["episode_revision"]
    if stage in ("visual", "support"):
        graph = await call("task_graph.inspect")
        assert graph["task_id"] == episode and graph["revision"] == r["graph_revision"]
        capture, tick = r["capture"], r["tick"]
        assert capture.isdecimal()
        if stage == "support":
            return await call("geometry.support_under", episode_id=episode, capture=capture, tick=tick,
                              centre_m=r["centre_m"], radius_m=r["radius_m"])
        masks = None
        if r.get("prompt"):
            # Associate masks only with the exact acquisition supplied to the model.
            image = Path(r["image"])
            assert image.name == capture + ".png" and image.parent.name == "onboard"
            response = await call("sam3.detect", image=str(image), prompt=r["prompt"])
            masks = []
            for i, result in enumerate(response["results"]):
                name = image.with_name(f"{capture}-mask-{i}.png")
                shutil.move(result["mask"], name)
                masks.append(str(name))
        if r["entity"] == "payload":
            assert masks is not None
            return dict(capture=capture, tick=tick, masks=masks)
        assert r["entity"] == "destination"
        sample = await call("perception.localize", episode_id=episode, entity="entity.destination",
                            capture=capture, tick=tick, masks=masks)
        estimate = await call("belief.update_track", episode_id=episode, entity="entity.destination",
                              sample=sample, capture_s=r["capture_s"], expires_s=r["capture_s"] + .8)
        return dict(sample=sample, estimate=estimate)
    if stage == "preview":
        # Reading measurements for deliberation must not invalidate a moving prefix.
        graph = await call("task_graph.inspect")
        assert graph["task_id"] == episode and graph["revision"] == r["graph_revision"]
        if r.get("require_idle"):
            assert (await call("execution.inspect"))["active"] is None
        return state
    if stage == "sense":
        await call("belief.upsert", revision=revision, belief=dict(
            key=f"sample.{revision}", value=r["observation"], kind="env", confidence=.8, frame="world",
            source="head_rgbd_fk_odometry_touch", stamp_s=time.time()))
        return await call("belief.inspect")
    graph = await call("task_graph.inspect")
    if stage == "intent":
        assert r["observation_revision"] == revision
        nodes = [dict(id=f"action{i}", title=name, status="pending" if i else "running",
                      note=f"Observation {revision}, pad {r['pad_revision']}",
                      depends_on=[f"action{i-1}"] if i else [], expected_evidence="Onboard feedback")
                 for i, name in enumerate(r["chain"])]
        if nodes[0]["title"] == "approach":
            selected = next(p for p in state["beliefs"][-1]["value"]["pad_observations"]
                            if p["revision"] == r["pad_revision"])
            entity = "entity.destination"
            await call("belief.upsert", revision=revision, belief=dict(
                key=entity, value=selected, kind="env", confidence=.8, frame="world",
                source="head_rgbd", stamp_s=time.time()))
            nodes[0]["parameters"] = dict(entity=entity, initial_revision=selected["revision"])
        return await call("task_graph.save", revision=graph["revision"],
                          graph=dict(task_id=episode, objective=r["objective"], nodes=nodes))
    assert graph["task_id"] == episode and graph["revision"] == r["graph_revision"]
    if stage in ("track", "publish_track", "base_plan"):
        node = graph["nodes"][0]
        assert node["title"] == "approach" and node["status"] == "running"
        params = node["parameters"]
        entity = params["entity"]
        pad = next(b["value"] for b in state["beliefs"] if b["key"] == entity)
        assert pad["revision"] == r["pad_revision"]
        if stage == "track":
            return await call("perception.observe", episode_id=episode, entity=entity,
                              observation=r["observation"], reference_revision=pad["revision"],
                              source_tick=r["tick"])
        if stage == "publish_track":
            assert (await call("execution.inspect"))["active"] is None
            track = await call("perception.confirmed", episode_id=episode, entity=entity,
                               reference_revision=pad["revision"], tick=r["tick"])
            assert track["revision"] == r["new_revision"]
            saved = await call("belief.upsert", revision=revision, belief=dict(
                key=entity, value=track, kind="env", confidence=.8, frame="world",
                source="perception.observe", stamp_s=time.time()))
            return dict(allowed=True, belief_revision=saved["revision"], entity=entity)
        face = pad["face"]
        goal = [pad["centre_m"][0] - r["offset_m"] * math.cos(face),
                pad["centre_m"][1] - r["offset_m"] * math.sin(face)]
        scene = await call("geometry.observe_ground", episode_id=episode, frame="world", stamp_s=time.time(),
                           revision=(await call("geometry.snapshot"))["revision"], **r["ground"])
        token = await call("planner.snapshot")
        ctx = token["context"]
        assert ctx["episode_id"] == episode and ctx["intent_revision"] == graph["revision"]
        assert ctx["scene_revision"] == scene["revision"] and ctx["belief_revision"] == revision
        plan = await call("planner.plan_base", expected=ctx, node_id=node["id"], revision=token["revision"],
                          goal_xy_m=goal, goal_yaw_rad=face, limits=r["limits"])
        if plan["command"] is None:
            return dict(allowed=plan["selected"] is not None, plan=plan, command=None)
        reserved = await call("execution.submit", plan_revision=plan["revision"], expected=ctx,
                              observed_start_m=[*scene["base_xy_m"], 0.], observed_yaw_rad=scene["yaw_rad"],
                              tolerance_m=.09, yaw_tolerance_rad=.12, scope="ground_returns")
        return dict(allowed=True, command=reserved["active"]["command"], plan=plan, reservation=reserved)
    if stage == "base_feedback":
        feedback = await call("execution.observe", plan_revision=r["plan_revision"],
                              measured_end_m=[*r["xy_m"], 0.], measured_yaw_rad=r["yaw_rad"])
        return dict(allowed=True, feedback=feedback)
    if stage == "base_cancel":
        return await call("execution.cancel", plan_revision=r["plan_revision"], reason=r["reason"])
    if stage == "outcome":
        if not r["reached"]:
            return await call("task_graph.update_node", node_id="action0", revision=graph["revision"],
                              status="failed", note=r["evidence"]["last"])
        return await call("task_graph.record_evidence", node_id="action0", revision=graph["revision"],
                          evidence=r["evidence"])
    assert graph["nodes"][0]["title"] == "pick"
    if stage == "reserve":
        start, goal, measured = r["start"], r["goal"], r["measured"]
        scope = "support_clearance"
        old = await call("geometry.snapshot")
        await call("geometry.observe_support", episode_id=episode, revision=old["revision"], frame="world",
                   stamp_s=time.time(), centre_m=[*goal[:2], r["surface_z"]], radius_m=.25)
        token = await call("planner.snapshot")
        plan = await call("planner.plan", expected=token["context"], node_id="action0", revision=token["revision"],
                          candidates={"slide": [start, goal]}, half_extents_m=[.025, .025, .04], scope=scope)
        if not plan["selected"] or math.dist(start, measured) > .04 or measured[2] <= r["surface_z"] + .04:
            return dict(allowed=False, plan=plan)
        segment = await call("execution.submit", expected=plan["context"], plan_revision=plan["revision"],
                             observed_start_m=measured, tolerance_m=.04, scope=scope)
        return dict(allowed=segment["active"]["segment_m"] == [start, goal], segment=segment, plan=plan)
    if stage == "observe":
        feedback = await call("execution.observe", plan_revision=r["plan_revision"], measured_end_m=r["measured"])
        return dict(allowed=feedback["event"] == "reached", feedback=feedback)
    raise ValueError(stage)


finish(asyncio.run(run(args())))
