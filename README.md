# Mouse Open-Field DeepLabCut Analysis

This project analyzes the official DeepLabCut open-field demo video, m3v1mp4.mp4, and calculates mouse movement speed from tracked coordinates.

## Question

How does the mouse's locomotor speed vary during the open-field recording?

## Method

A ResNet-50 DeepLabCut model was trained on the demo's labeled frames. The tracked body parts were snout, left ear, right ear, and tailbase. The midpoint between snout and tailbase was used as an approximate body position. Speed was calculated from successive midpoint coordinates at 30 frames/s. Speed transitions were kept only when snout and tailbase likelihoods were at least 0.4; six transitions above 500 pixels/s were removed as tracking jumps. No spatial calibration was available, so speed is in pixels/s.

## Running the script

Run in a Colab environment after cloning the DeepLabCut repository and installing DeepLabCut 3.0.3. Place mouse_openfield_analysis.py in the DeepLabCut repository root and run it from there. The example project and video are included in that repository's examples folder. Training and video analysis may take several minutes and benefit from a GPU runtime.

The script writes a tracking-coordinate CSV, a movement-speed plot, and a representative overlay frame to the mouse_openfield_assignment_outputs folder.

## Source video

DeepLabCut open-field demo: https://github.com/DeepLabCut/DeepLabCut/tree/main/examples/openfield-Pranav-2018-10-30
