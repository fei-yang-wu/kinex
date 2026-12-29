import asyncio
from guarded import guarded


def approach(belief, box, distance):
    return [box[2], distance], distance


asyncio.run(guarded("halo-push", "push_box", "box.push", "box_m", approach))
