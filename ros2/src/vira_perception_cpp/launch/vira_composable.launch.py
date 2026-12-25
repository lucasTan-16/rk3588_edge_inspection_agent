from launch import LaunchDescription
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode


def generate_launch_description():
    container = ComposableNodeContainer(
        name='vira_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container_mt',
        output='screen',
        composable_node_descriptions=[
            ComposableNode(
                package='vira_perception_cpp',
                plugin='vira::ImageSourceNode',
                name='vira_image_source',
                parameters=[{
                    'resize_w': 1920,
                    'resize_h': 1080,
                    'fps': 30.0,
                    'max_frames': 120,
                    'qos_policy': 'latest',
                }],
                extra_arguments=[{'use_intra_process_comms': True}],
            ),
            ComposableNode(
                package='vira_perception_cpp',
                plugin='vira::YoloDetectorNode',
                name='vira_yolo_detector',
                parameters=[{
                    'backend': 'stub',
                    'qos_policy': 'latest',
                    'sim_infer_ms': 0.0,
                }],
                extra_arguments=[{'use_intra_process_comms': True}],
            ),
            ComposableNode(
                package='vira_perception_cpp',
                plugin='vira::ComplianceControlNode',
                name='vira_compliance_control',
                parameters=[{
                    'qos_policy': 'latest',
                }],
                extra_arguments=[{'use_intra_process_comms': True}],
            ),
        ],
    )
    return LaunchDescription([container])
