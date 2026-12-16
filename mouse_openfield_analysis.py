"""DeepLabCut open-field demo analysis and movement-speed calculation."""
from pathlib import Path
import glob
import cv2
import deeplabcut
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# In Colab, clone DeepLabCut/DeepLabCut and run this script from the repo root.
PROJECT = Path("examples/openfield-Pranav-2018-10-30")
CONFIG = str(PROJECT / "config.yaml")
VIDEO = [str(PROJECT / "videos/m3v1mp4.mp4")]
OUT = Path("mouse_openfield_assignment_outputs")
OUT.mkdir(exist_ok=True)
FPS = 30.0
LIKELIHOOD_CUTOFF = 0.4
SPEED_OUTLIER_CUTOFF_PX_S = 500.0

# The official demo includes labeled frames. Train, evaluate, and analyze the video.
deeplabcut.load_demo_data(CONFIG)
deeplabcut.train_network(CONFIG, shuffle=1, save_epochs=5, epochs=20, batch_size=8)
deeplabcut.evaluate_network(CONFIG, plotting=True)
deeplabcut.analyze_videos(CONFIG, VIDEO, videotype=".mp4")
deeplabcut.create_labeled_video(CONFIG, VIDEO)
deeplabcut.plot_trajectories(CONFIG, VIDEO)

# Read DLC coordinates and likelihoods from the analyzed video.
video_path = Path(VIDEO[0])
pose_files = sorted(video_path.parent.glob("*DLC*.h5"))
if not pose_files:
    raise FileNotFoundError("No DLC HDF5 tracking file found beside the video.")
pose = pd.read_hdf(pose_files[-1])
scorer = pose.columns.get_level_values("scorer")[0]
bodyparts = ["snout", "leftear", "rightear", "tailbase"]
n = len(pose)
data = {"frame": np.arange(n), "time_s": np.arange(n) / FPS}
for bp in bodyparts:
    for coord in ("x", "y", "likelihood"):
        data[f"{bp}_{coord}"] = pose[(scorer, bp, coord)].to_numpy()

# Estimate body position as the snout-tailbase midpoint.
valid = ((data["snout_likelihood"] >= LIKELIHOOD_CUTOFF) &
         (data["tailbase_likelihood"] >= LIKELIHOOD_CUTOFF))
x = np.where(valid, (data["snout_x"] + data["tailbase_x"]) / 2, np.nan)
y = np.where(valid, (data["snout_y"] + data["tailbase_y"]) / 2, np.nan)
speed_raw = np.full(n, np.nan)
adjacent = valid[1:] & valid[:-1]
idx = np.flatnonzero(adjacent) + 1
speed_raw[idx] = np.hypot(x[idx] - x[idx - 1], y[idx] - y[idx - 1]) * FPS
speed = speed_raw.copy()
speed[speed > SPEED_OUTLIER_CUTOFF_PX_S] = np.nan

data["body_midpoint_x_px"] = x
data["body_midpoint_y_px"] = y
data["speed_raw_px_per_s"] = speed_raw
data["speed_px_per_s"] = speed
pd.DataFrame(data).to_csv(OUT / "mouse_tracking_coordinates_and_speed.csv", index=False)

plt.figure(figsize=(11, 4))
plt.plot(data["time_s"], speed, linewidth=0.7, color="#2458a6")
plt.xlabel("Time (s)")
plt.ylabel("Movement speed (pixels/s)")
plt.title("Mouse open-field movement speed")
plt.xlim(0, (n - 1) / FPS)
plt.tight_layout()
plt.savefig(OUT / "mouse_movement_speed.png", dpi=200)
plt.close()

# Save a representative frame from the labeled tracking video.
labeled = glob.glob(str(video_path.parent / "*snapshot* p40_labeled.mp4"))
if not labeled:
    labeled = glob.glob(str(video_path.parent / "*p40_labeled.mp4"))
if labeled:
    cap = cv2.VideoCapture(labeled[0])
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(FPS))
    ok, frame = cap.read()
    cap.release()
    if ok:
        cv2.imwrite(str(OUT / "representative_tracking_overlay.png"), frame)

print(f"Frames: {n}; duration: {(n - 1) / FPS:.2f} s")
print(f"Valid speed transitions: {np.isfinite(speed_raw).sum()}")
print(f"Removed >{SPEED_OUTLIER_CUTOFF_PX_S:g} px/s transitions: {(speed_raw > SPEED_OUTLIER_CUTOFF_PX_S).sum()}")
print(f"Median cleaned speed: {np.nanmedian(speed):.2f} px/s")
print(f"Mean cleaned speed: {np.nanmean(speed):.2f} px/s")
