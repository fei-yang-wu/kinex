"""Reserve a vertical posture change using only FK and gravity in the local stance frame.

This is a stance check at skill boundaries. It predicts neither horizontal motion
nor contacts and cannot establish balance. The HALO policy owns the motion.
"""
import asyncio

from kinex import args, device, finish


async def run(request):
    async def state():
        snapshot = await device("g1").service("robot_state")()
        return snapshot["time_s"], [0., 0., snapshot["support_height_fk_m"]]

    stamp, measured = await state()
    execution = device("execution")
    if "plan_revision" in request:
        observed = await execution.service("observe")(
            plan_revision=request["plan_revision"], measured_end_m=measured)
        return dict(feedback=observed, measured=measured, time_s=stamp,
                    allowed=observed["event"] == "reached" and measured[2] > .30)

    # The moving local frame is centred horizontally below the pelvis. Only vertical
    # separation from the lowest sole is constrained, with feet assumed on level ground.
    geometry = device("geometry")
    scene = await geometry.service("snapshot")()
    scope = "support_clearance"
    updated = await geometry.service("observe_support")(
        episode_id=request["episode"], frame="local_stance", revision=scene["revision"],
        stamp_s=stamp, centre_m=[0., 0., 0.], radius_m=.20)
    planner = device("planner")
    token = await planner.service("snapshot")()
    goal = [0., 0., request["height_m"]]
    plan = await planner.service("plan")(
        expected=token["context"], node_id=request["node"], revision=token["revision"],
        candidates={"stance": [measured, goal]}, half_extents_m=[.08, .08, .30], scope=scope)
    now, current = await state()
    result = dict(scene=updated, plan=plan, time_s=now, measured=current, allowed=False)
    if plan["selected"] != "stance" or abs(current[2] - measured[2]) > .04 or current[2] <= .30:
        return result
    result["segment"] = await execution.service("submit")(
        expected=plan["context"], plan_revision=plan["revision"], observed_start_m=current,
        tolerance_m=.18, scope=scope)
    result["allowed"] = result["segment"]["active"]["segment_m"] == [measured, goal]
    return result


finish(asyncio.run(run(args())))
