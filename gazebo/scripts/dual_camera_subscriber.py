import os
import time
import threading

from PIL import Image
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image as GzImage


FRONT_TOPIC = "/uav/front_camera"
DOWN_TOPIC = "/uav/down_camera"

OUTPUT_DIR = "/workspace/data/live"

FRONT_PATH = os.path.join(OUTPUT_DIR, "front.png")
DOWN_PATH = os.path.join(OUTPUT_DIR, "down.png")

def reset_image_files():
    for path in (FRONT_PATH, DOWN_PATH):
        if os.path.exists(path):
            os.remove(path)
            print(f"[INIT] Removed old image: {path}")

os.makedirs(OUTPUT_DIR, exist_ok=True)


front_count = 0
down_count = 0

lock = threading.Lock()


def save_image(msg, path):
    """
    Convert Gazebo RGB image message to PNG.
    """

    width = msg.width
    height = msg.height

    image = Image.frombytes(
        "RGB",
        (width, height),
        msg.data,
    )

    # Write to temporary file first.
    # This prevents VLA model from reading a half-written PNG.
    temp_path = path + ".tmp"

    image.save(
        temp_path,
        format="PNG",
    )

    os.replace(temp_path, path)


def front_callback(msg):
    global front_count

    try:
        save_image(msg, FRONT_PATH)

        with lock:
            front_count += 1

    except Exception as e:
        print("[Front camera error]", e)


def down_callback(msg):
    global down_count

    try:
        save_image(msg, DOWN_PATH)

        with lock:
            down_count += 1

    except Exception as e:
        print("[Down camera error]", e)


def main():

    node = Node()

    print("=" * 60)
    print("Gazebo Dual Camera Subscriber")
    print("=" * 60)

    print("Front topic :", FRONT_TOPIC)
    print("Down topic  :", DOWN_TOPIC)
    print("Output      :", OUTPUT_DIR)

    print()

    if not node.subscribe(
        GzImage,
        FRONT_TOPIC,
        front_callback,
    ):
        raise RuntimeError(
            f"Failed to subscribe to {FRONT_TOPIC}"
        )

    if not node.subscribe(
        GzImage,
        DOWN_TOPIC,
        down_callback,
    ):
        raise RuntimeError(
            f"Failed to subscribe to {DOWN_TOPIC}"
        )

    print("Subscriptions created.")
    print("Waiting for images...")
    print()

    previous_front = 0
    previous_down = 0

    try:

        while True:

            time.sleep(1)

            with lock:
                current_front = front_count
                current_down = down_count

            front_fps = current_front - previous_front
            down_fps = current_down - previous_down

            previous_front = current_front
            previous_down = current_down

            print(
                f"Front: {current_front:6d} "
                f"({front_fps:2d} FPS) | "
                f"Down: {current_down:6d} "
                f"({down_fps:2d} FPS)"
            )

    except KeyboardInterrupt:

        print()
        print("Subscriber stopped.")


if __name__ == "__main__":
    reset_image_files()
    main()