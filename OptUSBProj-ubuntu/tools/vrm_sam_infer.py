"""Re-run the Studio Fast SAM worker on a recorded RGB-D sequence for VRM replay."""

import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

from vrm_sam_replay import camera_matrix

FIELDS = ("pred_keypoints_2d", "pred_keypoints_3d", "pred_joint_coords",
          "pred_global_rots", "pred_cam_t")
PREFIX = "@@SAM3D "


def extract(studio, recording, dest, stride):
    dest.mkdir(parents=True, exist_ok=True)
    calibration = json.loads((recording / "camera.json").read_text())["raw_calibration"]
    intrinsics = calibration["color_intrinsics"]
    matrix = camera_matrix(intrinsics)
    distortion = np.array([calibration["color_distortion"].get(name, 0.) for name in
                           ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")])
    size = (intrinsics["width"], intrinsics["height"])
    maps = cv2.initUndistortRectifyMap(matrix, distortion, None, matrix, size, cv2.CV_16SC2)
    rows = [json.loads(line) for line in (recording / "frames.jsonl").read_text().splitlines()]
    samples = []
    with tempfile.TemporaryDirectory(prefix="wt901-sam-") as temp, (dest / "sam.log").open("w") as log:
        worker = subprocess.Popen(
            [sys.executable, str(studio / "studio_paths.py"), "--launch", "fast"],
            cwd=studio, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )

        def receive(kinds):
            for line in worker.stdout:
                if not line.startswith(PREFIX):
                    log.write(line)
                    continue
                message = json.loads(line.removeprefix(PREFIX))
                if message["type"] == "fatal":
                    raise RuntimeError(message["message"])
                if message["type"] in kinds:
                    return message
            raise RuntimeError("SAM worker exited before returning a result")

        try:
            ready = receive({"ready"})
            config = ready["actual_config"]
            (dest / "sam-config.json").write_text(json.dumps(config, indent=2))
            for row in rows[::stride]:
                frame = row["frame"]
                path = (recording / row["rgb"]).resolve()
                path.relative_to(recording)
                image = cv2.imread(str(path))
                if image is None or image.shape[1::-1] != size:
                    raise ValueError(f"无效录制 RGB 帧 {frame}")
                rectified = cv2.remap(image, *maps, cv2.INTER_LINEAR)
                success, jpeg = cv2.imencode(".jpg", rectified, [cv2.IMWRITE_JPEG_QUALITY, 96])
                if not success:
                    raise ValueError(f"RGB 帧编码失败 {frame}")
                request = dict(type="stream", config_id=ready["config_id"], job=str(frame),
                               frame_index=frame, jpeg=base64.b64encode(jpeg).decode("ascii"), output=temp,
                               inference_type=config["mode"], camera_intrinsics=intrinsics)
                worker.stdin.write(json.dumps(request) + "\n")
                worker.stdin.flush()
                result = receive({"stream_mesh", "error"})
                if result.get("job") != str(frame):
                    raise RuntimeError("SAM worker returned a different frame")
                if result["type"] == "error":
                    log.write(f'{frame}: {result["message"]}\n')
                    continue
                with np.load(result["path"]) as pose:
                    samples.append((frame, row["relative_time_s"], result["inference_seconds"],
                                    *(pose[key] for key in FIELDS)))
                if len(samples) % 30 == 0:
                    print(f"有效姿态 {len(samples)} / {len(rows[::stride])}", flush=True)
        finally:
            worker.stdin.close()
            try:
                worker.wait(timeout=15)
            except subprocess.TimeoutExpired:
                worker.terminate()
                worker.wait(timeout=10)
    if not samples:
        raise RuntimeError("录制未产生有效 SAM 姿态")
    fields = ("frame", "time", "inference_s", *FIELDS)
    np.savez_compressed(dest / "sam-predictions.npz",
                        **{key: np.stack(value) for key, value in zip(fields, zip(*samples))})
    print(f"已写入 {len(samples)} 帧")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studio", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    cv2.setNumThreads(2)
    extract(args.studio.resolve(), args.recording.resolve(), args.output.resolve(), args.stride)
