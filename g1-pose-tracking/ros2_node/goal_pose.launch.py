from launch.events import Shutdown
from launch import LaunchDescription
from launch_ros.actions import Node, SetRemap
from launch.actions import ExecuteProcess
from launch.event_handlers import OnProcessExit
from launch.substitutions import PathJoinSubstitution, LaunchConfiguration
from launch_ros.substitutions import FindPackageShare
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    GroupAction,
    RegisterEventHandler,
    EmitEvent,
)
from launch.conditions import IfCondition, UnlessCondition


def generate_launch_description():
    odommodestate_arg = DeclareLaunchArgument(
        "odommodestate",
        default_value="false",
        description=(
            "Use SportModeState (/odommodestate) instead of Odometry (/Odometry). "
            "Also skips livox/fast_lio and uses the pelvis-based TF setup."
        ),
    )
    odommodestate = LaunchConfiguration("odommodestate")

    realsense_camera_node = Node(
        package="realsense2_camera",
        executable="realsense2_camera_node",
        output="screen",
    )

    # Normal mode: reference_frame=camera_init (frames come from fast_lio)
    aruco_single_launch_normal = GroupAction(
        condition=UnlessCondition(odommodestate),
        actions=[
            SetRemap(src="/image", dst="/camera/camera/color/image_raw"),
            SetRemap(src="/camera_info", dst="/camera/camera/color/camera_info"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [FindPackageShare("aruco_ros"), "launch", "single.launch.py"]
                    )
                ),
                launch_arguments={
                    "reference_frame": "body",
                    "marker_id": "57",
                    "camera_frame": "camera_color_optical_frame",
                    "marker_size": "0.235",
                }.items(),
            ),
        ],
    )

    # odommodestate mode: reference_frame=odom (frames published by odom_tf_broadcaster)
    aruco_single_launch_odommodestate = GroupAction(
        condition=IfCondition(odommodestate),
        actions=[
            SetRemap(src="/image", dst="/camera/camera/color/image_raw"),
            SetRemap(src="/camera_info", dst="/camera/camera/color/camera_info"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [FindPackageShare("aruco_ros"), "launch", "single.launch.py"]
                    )
                ),
                launch_arguments={
                    "reference_frame": "odom",
                    "marker_id": "57",
                    "camera_frame": "camera_color_optical_frame",
                    "marker_size": "0.104",
                }.items(),
            ),
        ],
    )

    # Normal mode: body -> camera_link
    static_tf_publisher_normal = Node(
        condition=UnlessCondition(odommodestate),
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=[
            "0.06", "0", "0.025",
            "0", "0.0", "0",
            "body",
            "camera_link",
        ],
        output="screen",
    )

    # odommodestate mode: camera_color_optical_frame -> followpoint_frame
    static_tf_publisher_odommodestate = Node(
        condition=IfCondition(odommodestate),
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=[
            "0", "0", "0",
            "1.5708", "-1.5708", "0",
            "camera_color_optical_frame",
            "followpoint_frame",
        ],
        output="screen",
    )

    # pelvis is where /odommodestate position is referenced; camera is 54 cm above
    static_tf_pelvis_to_camera = Node(
        condition=IfCondition(odommodestate),
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=["0", "0", "0.54", "0", "0.785", "0", "pelvis", "camera_link"],
        output="screen",
    )

    livox_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("livox_ros_driver2"), "launch_ROS2", "msg_MID360_launch.py"]
            )
        ),
        condition=UnlessCondition(odommodestate),
    )

    fast_lio_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("fast_lio"), "launch", "mapping.launch.py"]
            )
        ),
        condition=UnlessCondition(odommodestate),
    )

    odom_tf_broadcaster_node = Node(
        condition=IfCondition(odommodestate),
        package="convert_pose_msg",
        executable="odom_tf_broadcaster",
        output="screen",
    )

    # Goal node script (goal_pose_node.py), passed as node_script:=<path>
    node_script_arg = DeclareLaunchArgument(
        "node_script",
        description="Path to goal_pose_node.py",
    )
    # filter_alpha: EMA filter of the goal (0.2 = default; 1.0 = no filter)
    filter_alpha_arg = DeclareLaunchArgument("filter_alpha", default_value="0.2")
    convert_pose_node = ExecuteProcess(
        cmd=["python3", LaunchConfiguration("node_script"),
             "--ros-args", "-p", ["use_odommodestate:=", odommodestate],
             "-p", ["filter_alpha:=", LaunchConfiguration("filter_alpha")]],
        output="screen",
    )

    shutdown_on_convert_pose_exit = RegisterEventHandler(
        OnProcessExit(
            target_action=convert_pose_node,
            on_exit=[EmitEvent(event=Shutdown())],
        )
    )

    return LaunchDescription([
        odommodestate_arg,
        node_script_arg,
        filter_alpha_arg,
        livox_launch,
        fast_lio_launch,
        realsense_camera_node,
        aruco_single_launch_normal,
        aruco_single_launch_odommodestate,
        static_tf_publisher_normal,
        static_tf_publisher_odommodestate,
        static_tf_pelvis_to_camera,
        odom_tf_broadcaster_node,
        convert_pose_node,
        shutdown_on_convert_pose_exit,
    ])
