"""Kinex exec program. Reserve one native grasp slide and verify its measured endpoint."""
import asyncio
import math

from kinex import args, device, finish


async def main(request):
    async def call(name, **kw):
        owner, operation = name.split(".")
        return await device(owner).service(operation)(**kw)

    episode = request["episode"]
    stage = request["stage"]
    scope = "support_clearance"
    if stage == "reserve":
        # This is a candidate for checking alignment, not a habit for completing the whole task.
        memory = await call("belief.inspect")
        if memory["episode_id"] != episode:
            memory = await call("belief.reset_episode", revision=memory["episode_revision"], episode_id=episode)
            revision = memory["revision"]
        else:
            revision = memory["episode_revision"]
        matches = await call("habit.match", domain="grasp_alignment", tags=["support"])
        plan_id = "approach"
        before = await call("task_graph.inspect")
        graph = await call("task_graph.save", revision=before["revision"], graph={
            "task_id": episode, "objective": "Align the open grasp pocket above its support",
            "nodes": [dict(id=plan_id, title="Align", expected_evidence="FK endpoint error in metres")]})
        start, goal, measured = request["start"], request["goal"], request["measured"]
        surface = request["surface_z"]
        stamp = request["stamp_s"]
        await call("belief.upsert", revision=revision, belief=dict(
            key="grasp.support", kind="env", frame="world", stamp_s=stamp,
            value=dict(centre_m=[*goal[:2], surface]), source="head_rgbd_fk", confidence=.8))
        previous = await call("geometry.snapshot")
        scene = await call("geometry.observe_support", episode_id=episode, frame="world",
                           stamp_s=stamp, revision=previous["revision"],
                           centre_m=[*goal[:2], surface], radius_m=.25)
        token = await call("planner.snapshot")
        # Only the straight slide is supported by the native continuous-IK controller.
        # Margin around the pocket, not a bounding box for the full gripper.
        plan = await call("planner.plan", expected=token["context"], revision=token["revision"],
                          node_id=plan_id, candidates={"slide": [start, goal]},
                          half_extents_m=[.025, .025, .04], scope=scope)
        result = dict(allowed=False, scene=scene, plan=plan, graph_revision=graph["revision"],
                      start_error_m=math.dist(start, measured), matched=len(matches["habits"]))
        if plan["selected"] != "slide" or result["start_error_m"] > .04 or measured[2] - surface <= .04:
            return result
        segment = await call("execution.submit", expected=plan["context"], plan_revision=plan["revision"],
                             observed_start_m=measured, tolerance_m=.04, scope=scope)
        result.update(allowed=segment["active"]["segment_m"] == [start, goal], segment=segment)
        return result

    if stage != "observe":
        raise ValueError(stage)
    current = await call("execution.inspect")
    if not current["active"] or current["active"]["context"]["episode_id"] != episode:
        raise ValueError("no reservation for this episode")
    measured = request["measured"]
    feedback = await call("execution.observe", plan_revision=request["plan_revision"], measured_end_m=measured)
    result = dict(allowed=feedback["event"] == "reached", feedback=feedback)
    if result["allowed"]:
        graph = await call("task_graph.record_evidence", node_id="approach", revision=request["graph_revision"],
                           evidence=dict(measured_m=measured, error_m=feedback["error_m"], source="fk"))
        result["graph_revision"] = graph["revision"]
        registry = await call("habit.inspect")
        if not registry["habits"]:
            await call("habit.register", registry_revision=registry["registry_revision"], habit=dict(
                id="check-slide", name="Check grasp pocket clearance", domain="grasp_alignment",
                tags=["support"], entry="programs/check_slide.py", source_episodes=[episode],
                applies_when="Measured horizontal support and a straight slide in a common frame",
                guards=[{"pocket_clearance_m": .04, "max_error_m": .04}]))
        result["habit_status"] = (await call("habit.inspect"))["habits"][0]["status"]
    return result


finish(asyncio.run(main(args())))
