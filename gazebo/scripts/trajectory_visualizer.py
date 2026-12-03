#!/usr/bin/env python3

import argparse
import json
import math
import threading
import time

from gz.transport13 import Node
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.marker_pb2 import Marker
from gz.msgs10.empty_pb2 import Empty


# ============================================================
# Settings
# ============================================================

# Minimum movement before storing a new trajectory point.
MIN_POINT_DISTANCE = 0.05

# Marker service provided by Gazebo Marker Manager.
MARKER_SERVICE = "/marker"

# We only use ONE marker for the whole trajectory.
MARKER_NAMESPACE = "uav_trajectory"
MARKER_ID = 1000

# Trajectory line thickness.
LINE_WIDTH = 0.08

# Short timeout.
#
# IMPORTANT:
# In the current Gazebo environment, Node.request() may return
# (False,) even though Marker Manager successfully receives and
# renders the marker.
#
# Therefore, we do NOT use the return value as the success
# criterion.
MARKER_TIMEOUT = 50


# ============================================================
# Load configuration
# ============================================================

def load_config(config_path):

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    if "task_name" not in config:
        raise KeyError(
            "Missing 'task_name' in configuration file."
        )

    if "world_name" not in config:
        raise KeyError(
            "Missing 'world_name' in configuration file."
        )

    if "uav" not in config:
        raise KeyError(
            "Missing 'uav' in configuration file."
        )

    if "model_name" not in config["uav"]:
        raise KeyError(
            "Missing 'uav.model_name' in configuration file."
        )

    return config


# ============================================================
# Trajectory Visualizer
# ============================================================

class TrajectoryVisualizer:

    def __init__(self, config):

        # ----------------------------------------------------
        # Configuration
        # ----------------------------------------------------

        self.task_name = config["task_name"]
        self.world_name = config["world_name"]

        self.uav_model_name = (
            config["uav"]["model_name"]
        )

        self.initial_pose = (
            config["uav"].get(
                "initial_pose",
                {}
            )
        )

        # ----------------------------------------------------
        # Gazebo topic
        # ----------------------------------------------------

        self.pose_topic = (
            f"/world/{self.world_name}/pose/info"
        )

        # ----------------------------------------------------
        # Gazebo Transport
        # ----------------------------------------------------

        self.node = Node()

        # ----------------------------------------------------
        # Trajectory
        # ----------------------------------------------------

        self.trajectory = []

        self.last_position = None

        self.lock = threading.Lock()

        # ----------------------------------------------------
        # Marker update control
        #
        # The Gazebo callback only records new points.
        #
        # The main loop sends marker requests.
        # ----------------------------------------------------

        self.marker_needs_update = False

        self.total_marker_updates = 0


    # ========================================================
    # Pose callback
    # ========================================================

    def pose_callback(self, msg):

        for pose in msg.pose:

            # Only process the UAV model itself.
            if pose.name != self.uav_model_name:
                continue

            x = pose.position.x
            y = pose.position.y
            z = pose.position.z

            current_position = (
                x,
                y,
                z
            )

            with self.lock:

                # --------------------------------------------
                # First point
                # --------------------------------------------

                if self.last_position is None:

                    self.trajectory.append(
                        current_position
                    )

                    self.last_position = (
                        current_position
                    )

                    print(
                        f"Start trajectory | "
                        f"x={x:+.3f} "
                        f"y={y:+.3f} "
                        f"z={z:+.3f}"
                    )

                    return

                # --------------------------------------------
                # Distance from last stored point
                # --------------------------------------------

                px, py, pz = self.last_position

                distance = math.sqrt(
                    (x - px) ** 2
                    + (y - py) ** 2
                    + (z - pz) ** 2
                )

                # --------------------------------------------
                # Ignore tiny movements
                # --------------------------------------------

                if distance < MIN_POINT_DISTANCE:
                    return

                # --------------------------------------------
                # Store new point
                # --------------------------------------------

                self.trajectory.append(
                    current_position
                )

                self.last_position = (
                    current_position
                )

                self.marker_needs_update = True

                point_number = len(
                    self.trajectory
                )

            print(
                f"Point {point_number:4d} | "
                f"x={x:+.3f} "
                f"y={y:+.3f} "
                f"z={z:+.3f}"
            )

            return


    # ========================================================
    # Build complete trajectory marker
    # ========================================================

    def create_trajectory_marker(self):

        marker = Marker()

        # ----------------------------------------------------
        # Marker identity
        # ----------------------------------------------------

        marker.ns = MARKER_NAMESPACE
        marker.id = MARKER_ID

        # ----------------------------------------------------
        # Marker type
        # ----------------------------------------------------

        marker.action = Marker.ADD_MODIFY
        marker.type = Marker.LINE_LIST

        # ----------------------------------------------------
        # Explicit world-frame marker transform
        # ----------------------------------------------------
        #
        # All trajectory points are UAV world coordinates.
        #
        # Therefore:
        #
        # marker pose = world origin
        # parent      = empty
        #
        # point[] contains the actual world coordinates.
        # ----------------------------------------------------

        marker.parent = ""

        marker.pose.position.x = 0.0
        marker.pose.position.y = 0.0
        marker.pose.position.z = 0.0

        marker.pose.orientation.x = 0.0
        marker.pose.orientation.y = 0.0
        marker.pose.orientation.z = 0.0
        marker.pose.orientation.w = 1.0

        # ----------------------------------------------------
        # Line thickness
        # ----------------------------------------------------

        marker.scale.x = 1
        marker.scale.y = 1
        marker.scale.z = 1

        # ----------------------------------------------------
        # Red trajectory
        # ----------------------------------------------------

        marker.material.diffuse.r = 1.0
        marker.material.diffuse.g = 0.0
        marker.material.diffuse.b = 0.0
        marker.material.diffuse.a = 1.0

        marker.visibility = Marker.ALL

        # ----------------------------------------------------
        # Copy trajectory safely
        # ----------------------------------------------------

        with self.lock:

            trajectory_copy = list(
                self.trajectory
            )

        # ----------------------------------------------------
        # LINE_LIST format
        #
        # trajectory:
        #
        # P0, P1, P2, P3
        #
        # Marker points:
        #
        # P0, P1,
        # P1, P2,
        # P2, P3
        #
        # Each pair represents one line segment.
        # ----------------------------------------------------

        for i in range(
            len(trajectory_copy) - 1
        ):

            start = trajectory_copy[i]
            end = trajectory_copy[i + 1]

            # Start point
            point = marker.point.add()

            point.x = start[0]
            point.y = start[1]
            point.z = start[2]

            # End point
            point = marker.point.add()

            point.x = end[0]
            point.y = end[1]
            point.z = end[2]

        return marker, trajectory_copy


    # ========================================================
    # Update trajectory marker
    # ========================================================

    def update_marker(self):

        marker, trajectory_copy = (
            self.create_trajectory_marker()
        )

        # Need at least two trajectory points.
        if len(trajectory_copy) < 2:
            return

        # ----------------------------------------------------
        # Send marker
        # ----------------------------------------------------
        #
        # Do NOT interpret (False,) as marker failure.
        #
        # We already confirmed experimentally that Gazebo
        # receives and renders the marker even when the Python
        # binding returns (False,).
        # ----------------------------------------------------

        result = self.node.request(
            MARKER_SERVICE,
            marker,
            Marker,
            Empty,
            MARKER_TIMEOUT
        )

        self.total_marker_updates += 1

        # ----------------------------------------------------
        # Debug information
        # ----------------------------------------------------

        start = trajectory_copy[0]
        end = trajectory_copy[-1]

        segment_count = (
            len(trajectory_copy) - 1
        )

        print(
            f"Marker update {self.total_marker_updates:4d} | "
            f"points={len(trajectory_copy):4d} | "
            f"segments={segment_count:4d} | "
            f"start=({start[0]:+.2f}, "
            f"{start[1]:+.2f}, "
            f"{start[2]:+.2f}) | "
            f"end=({end[0]:+.2f}, "
            f"{end[1]:+.2f}, "
            f"{end[2]:+.2f})"
        )


    # ========================================================
    # Print configuration
    # ========================================================

    def print_configuration(self):

        print("=" * 70)
        print("UAV Trajectory Visualizer")
        print("=" * 70)

        print(
            f"Task           : "
            f"{self.task_name}"
        )

        print(
            f"World          : "
            f"{self.world_name}"
        )

        print(
            f"UAV model      : "
            f"{self.uav_model_name}"
        )

        print(
            f"Pose topic     : "
            f"{self.pose_topic}"
        )

        print(
            f"Marker service : "
            f"{MARKER_SERVICE}"
        )

        print(
            f"Marker         : "
            f"{MARKER_NAMESPACE}/{MARKER_ID}"
        )

        print(
            "Marker type    : "
            "LINE_LIST"
        )

        print(
            "Marker parent  : "
            "<world>"
        )

        print(
            "Marker pose    : "
            "(0, 0, 0)"
        )

        print(
            f"Line width     : "
            f"{LINE_WIDTH}"
        )

        print(
            f"Min distance   : "
            f"{MIN_POINT_DISTANCE} m"
        )

        print(
            f"Marker timeout : "
            f"{MARKER_TIMEOUT} ms"
        )

        print("=" * 70)


    # ========================================================
    # Run
    # ========================================================

    def run(self):

        self.print_configuration()

        # ----------------------------------------------------
        # Subscribe to UAV pose
        # ----------------------------------------------------

        success = self.node.subscribe(
            Pose_V,
            self.pose_topic,
            self.pose_callback
        )

        if not success:

            raise RuntimeError(
                f"Failed to subscribe to "
                f"{self.pose_topic}"
            )

        print()
        print("Waiting for UAV poses...")
        print("Press Ctrl+C to stop.")
        print("=" * 70)

        # ----------------------------------------------------
        # Main loop
        # ----------------------------------------------------

        try:

            while True:

                should_update = False

                with self.lock:

                    if self.marker_needs_update:

                        self.marker_needs_update = False

                        should_update = True

                if should_update:

                    self.update_marker()

                time.sleep(0.01)

        except KeyboardInterrupt:

            pass

        # ----------------------------------------------------
        # Summary
        # ----------------------------------------------------

        with self.lock:

            total_points = len(
                self.trajectory
            )

            if total_points > 0:

                first_position = (
                    self.trajectory[0]
                )

                last_position = (
                    self.trajectory[-1]
                )

            else:

                first_position = None
                last_position = None

        print()
        print("=" * 70)
        print("Trajectory visualizer stopped.")

        print(
            f"Trajectory points : "
            f"{total_points}"
        )

        print(
            f"Marker updates    : "
            f"{self.total_marker_updates}"
        )

        if first_position is not None:

            print(
                "Start position    : "
                f"({first_position[0]:+.3f}, "
                f"{first_position[1]:+.3f}, "
                f"{first_position[2]:+.3f})"
            )

            print(
                "Final position    : "
                f"({last_position[0]:+.3f}, "
                f"{last_position[1]:+.3f}, "
                f"{last_position[2]:+.3f})"
            )

        print("=" * 70)


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Gazebo UAV trajectory visualizer"
        )
    )

    parser.add_argument(
        "--config",
        required=True,
        help=(
            "Path to task configuration "
            "JSON file"
        )
    )

    args = parser.parse_args()

    config = load_config(
        args.config
    )

    visualizer = TrajectoryVisualizer(
        config
    )

    visualizer.run()


if __name__ == "__main__":
    main()