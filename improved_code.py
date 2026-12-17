import cv2
import threading

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class CameraPublisher(Node):

    def __init__(self):
        super().__init__('camera_publisher')

        self.stream_url = 'tcp://127.0.0.1:8888'

        self.cap = cv2.VideoCapture(
            self.stream_url,
            cv2.CAP_FFMPEG
        )

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            self.get_logger().error(
                'Could not open camera TCP stream'
            )
            raise RuntimeError(
                'Camera stream could not be opened'
            )

        self.bridge = CvBridge()

        self.publisher = self.create_publisher(
            Image,
            '/camera/image_raw',
            10
        )

        # Store ONLY the newest frame
        self.latest_frame = None
        self.frame_lock = threading.Lock()

        # Background camera reader
        self.capture_thread = threading.Thread(
            target=self.capture_loop,
            daemon=True
        )
        self.capture_thread.start()

        # Publish at ~30 FPS
        self.timer = self.create_timer(
            1.0 / 30.0,
            self.publish_frame
        )

        self.get_logger().info(
            'Low-latency camera publisher started'
        )

    def capture_loop(self):

        while rclpy.ok():

            ret, frame = self.cap.read()

            if not ret:
                continue

            # Replace old frame immediately
            with self.frame_lock:
                self.latest_frame = frame

    def publish_frame(self):

        with self.frame_lock:

            if self.latest_frame is None:
                return

            frame = self.latest_frame.copy()

        msg = self.bridge.cv2_to_imgmsg(
            frame,
            encoding='bgr8'
        )

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera'

        self.publisher.publish(msg)

    def destroy_node(self):

        if self.cap.isOpened():
            self.cap.release()

        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)

    node = CameraPublisher()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()