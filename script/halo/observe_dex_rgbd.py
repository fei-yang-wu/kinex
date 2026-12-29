"""Localize the dexterous object and the target pad from onboard RGB-D only.

Three paired `camera_head` and `camera_chest` acquisitions, each with the
camera's forward-kinematics pose from `g1/robot_state`, are fused into one
BeliefGraph. No world or scene pose of either landmark is read.
"""
import asyncio

from kinex import finish
from observe_rgbd import acquire

DEX = (("dex_object", "dex.pick", "obj_xyz", "obj"), ("target_pad", "target.place", "target_xyz", "target"))

if __name__ == "__main__":
    finish(asyncio.run(acquire("dex", DEX)))
