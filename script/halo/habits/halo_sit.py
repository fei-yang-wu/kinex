import asyncio
from guarded import guarded


def approach(belief, chair, distance):
    return [chair[2], distance], distance


asyncio.run(guarded("halo-sit", "sit", "chair.approach", "chair_m", approach))
