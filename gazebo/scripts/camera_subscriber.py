import os
import time
import threading

from PIL import Image as PILImage

from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image as GzImage


class CameraSubscriber:
    """
    Subscribe to a Gazebo RGB camera topic and keep
    the latest frame in memory.
    """

    def __init__(self, topic="/uav/camera"):
        self.topic = topic

        # Latest RGB image in memory
        self.latest_frame = None

        # Protect latest_frame because the callback
        # may run in another thread.
        self.lock = threading.Lock()

        # Count received frames
        self.frame_count = 0

        # Gazebo Transport node
        self.node = Node()

        subscribed = self.node.subscribe(
            GzImage,
            self.topic,
            self._image_callback
        )

        if not subscribed:
            raise RuntimeError(
                f"Failed to subscribe to {self.topic}"
            )

        print(f"Subscribed to {self.topic}")


    def _image_callback(self, msg: GzImage):
        """
        Called whenever Gazebo publishes a new camera frame.
        """

        width = msg.width
        height = msg.height

        # Camera is configured as R8G8B8:
        # 3 bytes per pixel.
        expected_size = width * height * 3

        if len(msg.data) != expected_size:
            print(
                f"Unexpected image size: "
                f"expected {expected_size}, "
                f"received {len(msg.data)}"
            )
            return

        # Convert raw Gazebo RGB bytes to a Pillow image
        image = PILImage.frombytes(
            "RGB",
            (width, height),
            msg.data
        )

        # Replace the previous frame with the newest frame
        with self.lock:
            self.latest_frame = image
            self.frame_count += 1


    def get_latest_frame(self):
        """
        Return a copy of the newest camera frame.

        Returns None if no frame has been received yet.
        """

        with self.lock:

            if self.latest_frame is None:
                return None

            return self.latest_frame.copy()


    def save_latest_frame(
        self,
        output_path="/workspace/gazebo/captured_images/latest.png"
    ):
        """
        Save the newest frame to a PNG file.
        """

        image = self.get_latest_frame()

        if image is None:
            print("No camera frame available.")
            return False

        directory = os.path.dirname(output_path)

        if directory:
            os.makedirs(directory, exist_ok=True)

        image.save(output_path)

        print(f"Image saved: {output_path}")

        return True


def main():

    camera = CameraSubscriber(
        topic="/uav/camera"
    )

    print("Waiting for camera frames...")
    print("Press Ctrl+C to stop.")

    try:

        previous_count = 0

        while True:

            time.sleep(1)

            current_count = camera.frame_count

            fps = current_count - previous_count

            previous_count = current_count

            print(
                f"Received frames: {current_count} "
                f"(~{fps} FPS)"
            )

    except KeyboardInterrupt:

        print("\nCamera subscriber stopped.")


if __name__ == "__main__":
    main()