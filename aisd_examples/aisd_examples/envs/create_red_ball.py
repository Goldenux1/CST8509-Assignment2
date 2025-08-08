import rclpy
from rclpy.node import Node
import math
import time
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import gymnasium as gym
from gymnasium import spaces
from irobot_create_msgs.msg import StopStatus


class CreateRedBallEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None):
        super().__init__()

        # Initialize ROS 2
        rclpy.init()

        # Instantiate the ROS node and keep a reference
        self.redball = RedBall()

        self.observation_space = spaces.Discrete(10)
        self.action_space = spaces.Discrete(641)
        self.state = 0
        self.render_mode = render_mode

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        rclpy.spin_once(self.redball)  # process callbacks to update position
        return self.redball.redball_position, {}

    def step(self, action):
        self.step_count += 1

        self.redball.publish_twist(action)

        # Run one callback iteration to start
        rclpy.spin_once(self.redball)

        # Wait until Create3 stops moving, with a small delay to avoid busy waiting
        while not self.redball.create3_is_stopped:
            rclpy.spin_once(self.redball)
            time.sleep(0.05)  # 50ms delay

        obs = self.redball.redball_position

        # Reward: negative normalized distance from center pixel 320
        reward = -abs(obs - 320) / 320.0

        terminated = (self.step_count >= 100)
        truncated = False
        info = {}

        return obs, reward, terminated, truncated, info

    def render(self):
        # No rendering for now
        pass

    def close(self):
        self.redball.destroy_node()
        rclpy.shutdown()


class RedBall(Node):
    """
    A Node to analyse red balls in images and publish the results
    """

    def __init__(self):
        super().__init__('redball')
        self.subscription = self.create_subscription(
            Image,
            'custom_ns/camera1/image_raw',
            self.listener_callback,
            10)
        self.subscription  # prevent unused variable warning

        # A converter between ROS and OpenCV images
        self.br = CvBridge()
        self.target_publisher = self.create_publisher(Image, 'target_redball', 10)
        self.twist_publisher = self.create_publisher(Twist, 'cmd_vel', 10)
        self.redball_position = 320

        self.create3_is_stopped = False
        self.stop_subscriber = self.create_subscription(
            StopStatus,
            '/stop_status',
            self.stop_status_callback,
            10
        )

    def stop_status_callback(self, msg):
        self.create3_is_stopped = msg.is_stopped
        self.get_logger().info(f"Robot stopped: {self.create3_is_stopped}")

    def listener_callback(self, msg):
      frame = self.br.imgmsg_to_cv2(msg)

      hsv_conv_img = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

      # Blue range (as you had originally)
      blue_lower = (110, 100, 100)
      blue_upper = (130, 255, 255)
      blue_mask = cv2.inRange(hsv_conv_img, blue_lower, blue_upper)

      blurred_mask = cv2.GaussianBlur(blue_mask, (9, 9), 3, 3)

      erode_element = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
      dilate_element = cv2.getStructuringElement(cv2.MORPH_RECT, (8, 8))
      eroded_mask = cv2.erode(blurred_mask, erode_element)
      dilated_mask = cv2.dilate(eroded_mask, dilate_element)

      detected_circles = cv2.HoughCircles(dilated_mask, cv2.HOUGH_GRADIENT, 1, 150,
                                          param1=100, param2=20, minRadius=2, maxRadius=2000)

      if detected_circles is not None:
          for circle in detected_circles[0, :]:
              circled_orig = cv2.circle(frame, (int(circle[0]), int(circle[1])), int(circle[2]), (0, 255, 0), thickness=3)
              self.redball_position = int(circle[0])  # Update position
              self.get_logger().info(f"Ball detected at x={self.redball_position}")
          self.target_publisher.publish(self.br.cv2_to_imgmsg(circled_orig))
      else:
          self.get_logger().info('No ball detected')
          self.redball_position = 320  # fallback to center
          self.target_publisher.publish(self.br.cv2_to_imgmsg(frame))  # still publish raw frame to avoid frozen display


    def publish_twist(self, action):
        angle = (action - 320) / 320 * (math.pi / 2)  # scale action to [-pi/2, pi/2]
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = angle
        self.twist_publisher.publish(twist)
        self.get_logger().info(f"Published Twist with angular.z = {angle:.2f}")


from gymnasium.envs.registration import register

register(
    id="aisd_examples/CreateRedBall-v0",
    entry_point="aisd_examples.envs.create_red_ball:CreateRedBallEnv",
)
