import pandas as pd
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

class SensoredStructure:
    """
    After recording your scene with `Sensor Recorder Pro`, use this class to read frames along with their corresponding camera matrices.
    """
    
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)

        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"Data directory does not exist: {self.data_dir}"
            )

        if not self.data_dir.is_dir():
            raise NotADirectoryError(
                f"Expected a directory, got: {self.data_dir}"
            )

        self.arkit_pose = self.data_dir / "arkit_pose.csv"

        video_files = list(self.data_dir.glob("*.mp4"))

        if not video_files:
            raise FileNotFoundError("No .mp4 video found in the recording directory.")

        if len(video_files) > 1:
            raise ValueError("Multiple .mp4 files found. Please specify which one to use.")

        self.video = video_files[0]

        # Extract frames from video
        self.cap = cv2.VideoCapture(self.video)

        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video: {self.video}")

        # Print information
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print("FPS:", fps)
        print("Total frames:", total_frames)
        print("Resolution:", width, "x", height)
        print("Duration:", total_frames / fps, "seconds")

        # Read pose for each frame
        self.df = pd.read_csv(
            self.arkit_pose,
            skiprows=9,
            comment="#"
        )

        if total_frames != len(self.df):
            raise ValueError(
                f"Video/pose count mismatch: "
                f"{total_frames} video frames vs {len(self.df)} pose rows."
            )

        required_columns = [
            "frame_index",
            "record_slot",
            "tx_m", "ty_m", "tz_m",
            "qw", "qx", "qy", "qz",
            "fx_px", "fy_px", "cx_px", "cy_px"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in self.df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in arkit_pose.csv: {missing_columns}"
            )

        self.df = self.df[required_columns].copy()
        self.df = self.df.dropna(subset=required_columns).reset_index(drop=True)

    def read_frame_and_pose(self, frame_idx):
        if not isinstance(frame_idx, (int, np.integer)):
            raise TypeError("frame_idx must be an integer")

        if frame_idx < 0 or frame_idx >= len(self.df):
            raise IndexError(f"Frame index {frame_idx} is outside the pose DataFrame")
    
        row = self.df.iloc[frame_idx]

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, img = self.cap.read()

        if not success or img is None:
            raise RuntimeError(
                f"Could not read video frame {frame_idx} "
                f"for pose row {frame_idx}."
            )
        
        K = np.array([
            [row["fx_px"], 0,            row["cx_px"]],
            [0,            row["fy_px"], row["cy_px"]],
            [0,            0,            1]
        ])
    
        # Quaternion: CSV (w, x, y, z) -> SciPy (x, y, z, w)
        q = np.array([row["qx"], row["qy"], row["qz"], row["qw"]])
    
        # Camera-to-world rotation
        R_wc = Rotation.from_quat(q).as_matrix()
    
        # Camera position in world coordinates
        C_w = np.array([row["tx_m"], row["ty_m"], row["tz_m"]])
        
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), K, R_wc, C_w

    def close(self):
        """Release video resources."""
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
