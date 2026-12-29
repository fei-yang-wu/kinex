"""Kinex-owned ROS node. Each provisioned device runs in its own host process."""
from pathlib import Path

from kinex.node import command_service, json_service, node_name
from rclpy.node import Node

from implementation import Device
from implementation.state import services


def create(profile, context):
    workspace = Path(__file__).resolve().parents[2]
    node = Node(node_name(profile), context=context)
    device = Device(workspace)
    for name in services(Device):
        json_service(node, profile["operations"][name], getattr(device, name))
    if "stop" in profile["operations"]:
        command_service(node, profile["operations"], {}, device.stop)
    return node
