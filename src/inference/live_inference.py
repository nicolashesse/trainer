"""
Real-time pose inference from webcam or video stream.
Draws keypoints and overlays feedback on each frame.
"""
import cv2
import mediapipe as mp
import numpy as np

from src.data.pose_extractor import extract_keypoints


mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


def run_live(model=None, device: str = "cpu"):
    """
    Open webcam and run pose estimation in real time.
    If a trained model is provided, overlays exercise classification.
    """
    cap = cv2.VideoCapture(0)
    sequence = []
    sequence_length = 30  # frames before making a prediction

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)

            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
            )

            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-sequence_length:]

            if model and len(sequence) == sequence_length:
                input_data = np.expand_dims(sequence, axis=0)
                # prediction = model.predict(input_data)
                # cv2.putText(image, prediction_label, ...)
                pass

            cv2.imshow("AI Trainer - Live Feed", image)
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_live()
