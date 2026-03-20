"""
Extracts pose keypoints from video frames using MediaPipe.
Produces normalized landmark sequences for downstream model training.
"""
import cv2
import mediapipe as mp
import numpy as np


mp_pose = mp.solutions.pose


def extract_keypoints(results) -> np.ndarray:
    """Flatten MediaPipe pose landmarks into a 1D array (33 landmarks x 4 values)."""
    if results.pose_landmarks:
        return np.array(
            [[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark]
        ).flatten()
    return np.zeros(33 * 4)


def extract_from_video(video_path: str, max_frames: int = None) -> np.ndarray:
    """
    Extract pose keypoints for every frame in a video file.

    Returns:
        np.ndarray of shape (n_frames, 132)
    """
    cap = cv2.VideoCapture(video_path)
    sequences = []

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if max_frames and frame_idx >= max_frames:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image)
            sequences.append(extract_keypoints(results))
            frame_idx += 1

    cap.release()
    return np.array(sequences)
