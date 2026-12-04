#!/usr/bin/env python3

import math

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Pose2D, PoseStamped
from visualization_msgs.msg import Marker
from builtin_interfaces.msg import Duration

from nav_msgs.msg import Odometry

try:
    from unitree_go.msg import SportModeState as _SportModeState
    _HAVE_SPORT_MODE = True
except ImportError:
    _HAVE_SPORT_MODE = False


class PoseStampedToPose2D(Node):
    def __init__(self) -> None:
        super().__init__("pose_stamped_to_pose2d")

        self.declare_parameter("use_odommodestate", False)
        use_odommodestate = (
            self.get_parameter("use_odommodestate").get_parameter_value().bool_value
        )

        self.declare_parameter("aruco_topic", "/aruco_single/pose")
        self.declare_parameter("odom_topic", "/odommodestate" if use_odommodestate else "/Odometry")
        self.declare_parameter("output_topic", "/goal_pose")
        self.declare_parameter("marker_topic", "/goal_pose_marker")
        self.declare_parameter("publish_rate_hz", 10.0)
        self.declare_parameter("offset_distance", 0.0)
        self.declare_parameter("filter_alpha", 0.2)
        # [PART 2] Arrival box: half-length forward (m). Goal inside the box -> publish (0, 0) = "you have arrived"
        self.declare_parameter("goal_box", 1.00)
        self.declare_parameter("goal_box_y", 0.30)  # half-width of the box sideways (m)
        # The ArUco pose comes in the ROBOT frame (launch file: reference_frame=body).
        # While the marker is seen, the goal is taken directly from the camera (no odometry -> no drift).
        # When the marker is lost, its last position is kept in the odometry map and tracked with odometry.
        self.declare_parameter("aruco_in_robot_frame", True)
        # The marker counts as "currently seen" if its last detection is younger than this (s)
        self.declare_parameter("aruco_fresh_s", 0.5)
        self.declare_parameter("odom_max_s", 3.0)  # [PART 3] Safety 1: marker lost longer than this -> stop
        self.declare_parameter("max_goal_dist", 7.0)  # [PART 3] Safety 2: goals farther than this are impossible -> stop

        aruco_topic = self.get_parameter("aruco_topic").get_parameter_value().string_value
        odom_topic = self.get_parameter("odom_topic").get_parameter_value().string_value
        output_topic = self.get_parameter("output_topic").get_parameter_value().string_value
        marker_topic = self.get_parameter("marker_topic").get_parameter_value().string_value
        publish_rate_hz = self.get_parameter("publish_rate_hz").get_parameter_value().double_value
        self.offset_distance = self.get_parameter("offset_distance").get_parameter_value().double_value
        filter_alpha = self.get_parameter("filter_alpha").get_parameter_value().double_value
        self.filter_alpha = max(0.0, min(1.0, filter_alpha))
        self.goal_box = self.get_parameter("goal_box").get_parameter_value().double_value
        self.goal_box_y = self.get_parameter("goal_box_y").get_parameter_value().double_value
        self.aruco_in_robot_frame = self.get_parameter("aruco_in_robot_frame").get_parameter_value().bool_value
        self.aruco_fresh_s = self.get_parameter("aruco_fresh_s").get_parameter_value().double_value
        self.odom_max_s = self.get_parameter("odom_max_s").get_parameter_value().double_value
        self.max_goal_dist = self.get_parameter("max_goal_dist").get_parameter_value().double_value

        self._marker_frame = "pelvis" if use_odommodestate else "body"

        # Latest data from each topic
        self._aruco_pose: PoseStamped | None = None
        self._pelvis_x: float | None = None
        self._pelvis_y: float | None = None
        self._pelvis_yaw: float | None = None
        self._aruco_time = None          # time of the last marker detection
        self._qr_map: tuple[float, float] | None = None  # last seen marker position in the odometry map (x, y)

        # EMA filter state (None until first successful computation)
        self._fx: float | None = None
        self._fy: float | None = None
        self._ftheta: float | None = None

        self.pub = self.create_publisher(Pose2D, output_topic, 10)
        self.marker_pub = self.create_publisher(Marker, marker_topic, 10)

        self.create_subscription(PoseStamped, aruco_topic, self._aruco_cb, 10)
        if use_odommodestate:
            if not _HAVE_SPORT_MODE:
                self.get_logger().fatal(
                    "use_odommodestate=true but unitree_go package is not available"
                )
                raise RuntimeError("unitree_go.msg.SportModeState not importable")
            self.create_subscription(_SportModeState, odom_topic, self._sport_mode_cb, 10)
        else:
            self.create_subscription(Odometry, odom_topic, self._odom_cb, 10)

        timer_period = 1.0 / max(publish_rate_hz, 0.1)
        self.timer = self.create_timer(timer_period, self._compute_and_publish)

        self.get_logger().info(f"Subscribing to aruco: {aruco_topic}, odom: {odom_topic}")
        self.get_logger().info(f"Publishing on {output_topic}")
        self.get_logger().info(f"Filter alpha: {self.filter_alpha} (0=max smoothing, 1=no filter)")

    def _aruco_cb(self, msg: PoseStamped) -> None:
        self._aruco_pose = msg
        self._aruco_time = self.get_clock().now()

    def _odom_cb(self, msg: Odometry) -> None:
        self._pelvis_x = msg.pose.pose.position.x
        self._pelvis_y = msg.pose.pose.position.y
        # Quaternion order: [x, y, z, w]
        q = msg.pose.pose.orientation
        qx, qy, qz, qw = q.x, q.y, q.z, q.w
        self._pelvis_yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

    def _sport_mode_cb(self, msg) -> None:  # msg: SportModeState
        self._pelvis_x = float(msg.position[0])
        self._pelvis_y = float(msg.position[1])
        # Unitree quaternion order: [w, x, y, z]
        q = msg.imu_state.quaternion
        qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        self._pelvis_yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

    def _qr_relative(self):
        """QR position (x, y) relative to the robot, or None if not available.
        - QR seen recently: directly from the camera (robot frame), no odometry -> no drift.
          Also stores it in the odom map so it can be remembered if it is lost.
        - QR lost: last stored map position, converted to the robot frame with odometry."""
        have_odom = self._pelvis_x is not None
        fresh = (
            self._aruco_pose is not None and self._aruco_time is not None and
            (self.get_clock().now() - self._aruco_time).nanoseconds * 1e-9 < self.aruco_fresh_s
        )
        if fresh:
            x = self._aruco_pose.pose.position.x
            y = self._aruco_pose.pose.position.y
            if have_odom:
                c, s = math.cos(self._pelvis_yaw), math.sin(self._pelvis_yaw)
                self._qr_map = (self._pelvis_x + c * x - s * y, self._pelvis_y + s * x + c * y)
            return x, y
        if self._qr_map is None or not have_odom:
            return None
        vx = self._qr_map[0] - self._pelvis_x
        vy = self._qr_map[1] - self._pelvis_y
        c, s = math.cos(-self._pelvis_yaw), math.sin(-self._pelvis_yaw)
        return vx * c - vy * s, vx * s + vy * c

    def _compute_and_publish(self) -> None:
        # [PART 3] Safety 1: marker lost for too long. Odometry (fast_lio) drifts and can jump,
        # so after odom_max_s without the marker we do not chase an odometry goal:
        # publish (0, 0, 0) and stand still until the marker is seen again.
        if self.aruco_in_robot_frame and self._aruco_time is not None:
            lost = (self.get_clock().now() - self._aruco_time).nanoseconds * 1e-9
            if lost > self.odom_max_s:
                self._fx, self._fy, self._ftheta = 0.0, 0.0, 0.0
                self.pub.publish(Pose2D())
                self._publish_marker(0.0, 0.0)
                return
        rel = self._qr_relative() if self.aruco_in_robot_frame else None
        if self.aruco_in_robot_frame and rel is None:
            out = Pose2D()
            if self._fx is not None:
                out.x = self._fx
                out.y = self._fy
                out.theta = self._ftheta
            else:
                # No marker seen yet: goal = where the robot is (stand still)
                out.x = 0.0
                out.y = 0.0
                out.theta = 0.0
            self.pub.publish(out)
            return
        if not self.aruco_in_robot_frame and (self._aruco_pose is None or self._pelvis_x is None):
            out = Pose2D()
            if self._fx is not None:
                out.x = self._fx
                out.y = self._fy
                out.theta = self._ftheta
            else:
                # No marker seen yet: goal = where the robot is (stand still)
                out.x = 0.0
                out.y = 0.0
                out.theta = 0.0
            self.pub.publish(out)
            return

        if self.aruco_in_robot_frame:
            x, y = rel
            # [PART 3] Safety 2: sanity check. The marker is never more than a few metres away, so a goal
            # farther than max_goal_dist means odometry (or the detection) has diverged.
            # Publish (0, 0, 0) immediately so the policy never chases an impossible goal.
            if math.hypot(x, y) > self.max_goal_dist:
                self._fx, self._fy, self._ftheta = 0.0, 0.0, 0.0
                self.pub.publish(Pose2D())
                self._publish_marker(0.0, 0.0)
                return
        else:
            # Unit 12 behaviour: ArUco position in the odometry frame, always via odometry
            ax = self._aruco_pose.pose.position.x
            ay = self._aruco_pose.pose.position.y
            vx = ax - self._pelvis_x
            vy = ay - self._pelvis_y
            yaw = self._pelvis_yaw
            cos_y = math.cos(-yaw)
            sin_y = math.sin(-yaw)
            x = vx * cos_y - vy * sin_y
            y = vx * sin_y + vy * cos_y

        raw = Pose2D()
        raw.theta = math.atan2(y, x)

        c = math.sqrt(x**2 + y**2)
        if c < 1e-6:
            raw.x = 0.0
            raw.y = 0.0
        else:
            scale = (c - self.offset_distance) / c
            raw.x = x * scale
            raw.y = y * scale

        # [PART 2] Arrival box: if the goal is inside it, we have arrived -> do not move (x = y = 0).
        # Applied BEFORE the filter, so the goal slides down to 0 smoothly and the robot brakes without a jerk.
        if abs(raw.x) < self.goal_box and abs(raw.y) < self.goal_box_y:
            raw.x = 0.0
            raw.y = 0.0
            # [PART 3] theta = 0 inside the box -> goal (0, 0, 0) -> the gait phase switches off
            # (it needs |error| < 0.1, heading included) -> the robot really stands still instead of swaying.
            raw.theta = 0.0

        # EMA filter: goal = a * new + (1 - a) * previous (a = filter_alpha = 0.2).
        # Removes the jumps of the detection. (theta is filtered along the shortest angle, to handle +-180 deg)
        a = self.filter_alpha
        if self._fx is None:
            self._fx, self._fy, self._ftheta = raw.x, raw.y, raw.theta
        else:
            fx, fy, ftheta = self._fx, self._fy, self._ftheta
            self._fx = a * raw.x + (1.0 - a) * fx
            self._fy = a * raw.y + (1.0 - a) * fy
            delta = math.atan2(
                math.sin(raw.theta - ftheta),
                math.cos(raw.theta - ftheta),
            )
            self._ftheta = ftheta + a * delta

        out = Pose2D()
        out.x = self._fx
        out.y = self._fy
        out.theta = self._ftheta

        self.pub.publish(out)
        self._publish_marker(out.x, out.y)

    def _publish_marker(self, x_a: float, y_a: float) -> None:
        marker = Marker()
        marker.header.frame_id = self._marker_frame
        marker.header.stamp = self.get_clock().now().to_msg()

        marker.ns = "goal_pose"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD

        marker.pose.position.x = x_a
        marker.pose.position.y = y_a
        marker.pose.position.z = 0.0
        marker.pose.orientation.w = 1.0

        marker.scale.x = 0.12
        marker.scale.y = 0.12
        marker.scale.z = 0.12

        marker.color.a = 1.0
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0

        marker.lifetime = Duration(sec=0, nanosec=0)

        self.marker_pub.publish(marker)


def main() -> None:
    rclpy.init()
    node = PoseStampedToPose2D()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
