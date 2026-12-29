#!/usr/bin/env python3
"""ASL folder (cam0, cam1, imu0) -> ROS 1 bag for ros1_serial_msckf.

Only needed for the maplab part of ov_maplab (see kosha/README.md); the
benchmark itself (run_ovmaplab.py) reads the ASL folder directly. Run it in
the ROS environment (the ov_maplab Docker image), which provides rosbag:

    python3 asl_to_rosbag.py /datasets/lamaria/R_01_easy /datasets/lamaria/R_01_easy.bag
    python3 asl_to_rosbag.py <asl-folder> <out.bag> --max-frames 1000

Topics: /cam0/image_raw, /cam1/image_raw (mono8), /imu0. The header stamps
are the dataset timestamps, which is what the track file refers to.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kosha_ovmaplab.dataset import EurocDataset  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("asl_folder")
    p.add_argument("bag")
    p.add_argument("--max-frames", type=int, default=0)
    args = p.parse_args()

    import rosbag
    import rospy
    from sensor_msgs.msg import Image, Imu

    def stamp(t_ns: int):
        return rospy.Time(int(t_ns // 1_000_000_000), int(t_ns % 1_000_000_000))

    data = EurocDataset(args.asl_folder)
    n = len(data) if args.max_frames <= 0 else min(len(data), args.max_frames)
    t_last = int(data.image_t_ns[n - 1])
    with rosbag.Bag(args.bag, "w") as bag:
        for k in range(len(data.imu_t_ns)):
            t_ns = int(data.imu_t_ns[k])
            if t_ns > t_last + 1_000_000_000:
                break
            msg = Imu()
            msg.header.stamp = stamp(t_ns)
            msg.header.frame_id = "imu0"
            msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = map(float, data.gyro[k])
            msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = map(float, data.accel[k])
            bag.write("/imu0", msg, msg.header.stamp)
        for i in range(n):
            t_ns = int(data.image_t_ns[i])
            for c, img in enumerate(data.load_images(i)):
                if img.ndim == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                msg = Image()
                msg.header.stamp = stamp(t_ns)
                msg.header.frame_id = f"cam{c}"
                msg.height, msg.width = img.shape[:2]
                msg.encoding = "mono8"
                msg.is_bigendian = 0
                msg.step = img.shape[1]
                msg.data = img.tobytes()
                bag.write(f"/cam{c}/image_raw", msg, msg.header.stamp)
            if (i + 1) % 500 == 0:
                print(f"{i + 1} / {n} frames")
    print(f"wrote {args.bag}: {n} frames")


if __name__ == "__main__":
    main()
