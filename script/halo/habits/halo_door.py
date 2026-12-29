import asyncio
from guarded import guarded


def opening(belief, hinge, distance):
    gap = belief["gap_m"]
    return [*hinge[:2], gap], gap


asyncio.run(guarded("halo-door", "sidewalk", "door.geometry", "hinge_m", opening))
