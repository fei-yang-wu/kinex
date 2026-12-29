"""Read-only ROS client on the domain leased by the launched episode."""
import json
import sys
import time
from pathlib import Path

import rclpy
from custom_interfaces.srv import Json
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node


def capture_head(node, directory, mode):
    import cv2
    import numpy as np
    from sensor_msgs.msg import Image
    from rgbd import annotate, components

    folder = directory / "pip_frames"
    folder.mkdir()
    index, last = 0, -1.

    def receive(msg):
        nonlocal index, last
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp < last + .19:
            return
        last = stamp
        assert msg.encoding == "rgb8"
        rgb = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :3*msg.width]
        rgb = rgb.reshape(msg.height, msg.width, 3).copy()
        detections = list(components(rgb, mode))
        for key, rect, _ in detections:
            annotate(rgb, key, rect)
        filename = f"frame_{index:04d}.jpg"
        if not cv2.imwrite(str(folder / filename), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise IOError(filename)
        with (folder / "manifest.jsonl").open("a") as file:
            row = dict(sim_t_s=stamp, file=filename, boxes={k: rect for k, rect, _ in detections})
            print(json.dumps(row), file=file)
        index += 1

    node.create_subscription(Image, "/camera_head/image", receive, 2)


def poll(node, directory):
    # The annotated inset looks for the landmarks of one showcase: box or dex.
    # Scene samples below are for replay scoring only, never for control.
    mode = {"rgbd": "box", "dex": "dex"}.get(sys.argv[2] if len(sys.argv) > 2 else "")
    if mode:
        capture_head(node, directory, mode)
    clients = [node.create_client(Json, f"g1/{name}_state") for name in ("robot", "scene")]
    for client in clients:
        if not client.wait_for_service(timeout_sec=15.):
            raise TimeoutError(client.srv_name)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    failures = 0
    with (directory / "telemetry.jsonl").open("w", buffering=1) as log:
        while not (directory / ".stop").exists():
            start = time.monotonic()
            replies = [c.call_async(Json.Request(request="{}")) for c in clients]
            # One executor services both in-flight requests. Discard an incomplete
            # pair together so stale samples never get a new acquisition time.
            while not all(r.done() for r in replies) and time.monotonic() - start < .25:
                executor.spin_once(timeout_sec=.02)
            if not all(r.done() and r.result().success for r in replies):
                failures += 1
                for client, reply in zip(clients, replies):
                    if not reply.done():
                        client.remove_pending_request(reply)
                    elif not reply.result().success:
                        print(reply.result().message, file=sys.stderr)
                if failures >= 20:
                    raise RuntimeError("lost ROS telemetry")
                time.sleep(.02)
                continue
            failures = 0
            robot, scene = [json.loads(r.result().response) for r in replies]
            stamp = robot["time_s"]
            sample = dict(wall_ms=time.time_ns() // 1_000_000, sim_t_s=stamp, robot=robot, scene=scene)
            log.write(json.dumps(sample, allow_nan=False) + "\n")
            print(stamp, flush=True)
            while (remaining := .1 - (time.monotonic() - start)) > 0:
                executor.spin_once(timeout_sec=remaining)

    executor.shutdown()


if __name__ == "__main__":
    rclpy.init()
    node = Node("halo_showcase_telemetry")
    try:
        poll(node, Path(sys.argv[1]))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
