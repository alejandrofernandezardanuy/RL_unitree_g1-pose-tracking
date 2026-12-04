#!/bin/bash
# Launches the perception + goal stack on the G1 (RealSense + ArUco + Livox MID-360 + FAST-LIO + goal node).
# Adjust the workspace paths to your robot.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
unset CYCLONEDDS_HOME
source /opt/ros/humble/setup.bash
source ~/git-repo/unitree_ros2/cyclonedds_ws/install/setup.bash
source ~/ros2_ws/install/setup.bash
ros2 launch "$DIR/goal_pose.launch.py" node_script:="$DIR/goal_pose_node.py"
