import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ----------------------------
# Finger Counting Function
# ----------------------------
def count_fingers(hand_landmarks):
    """
    Counts open fingers using landmark positions
    """
    tips = [4, 8, 12, 16, 20]
    fingers = 0

    # Thumb (x-axis comparison)
    if hand_landmarks[4].x > hand_landmarks[3].x:
        fingers += 1

    # Other fingers (y-axis comparison)
    for tip in tips[1:]:
        if hand_landmarks[tip].y < hand_landmarks[tip - 2].y:
            fingers += 1

    return fingers


# ----------------------------
# Load MediaPipe Hand Model
# ----------------------------
base_options = python.BaseOptions(
    model_asset_path="models/hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)


# ----------------------------
# Phone Camera (FORCED DSHOW)
# ----------------------------
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(2, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Phone camera not detected")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Camera started successfully")


# ----------------------------
# Main Loop
# ----------------------------
while True:
    ret, frame = cap.read()

    if not ret:
        print("WARNING: Frame not received, retrying...")
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect(mp_image)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:

            # Count fingers
            fingers = count_fingers(hand_landmarks)

            # Draw landmarks
            h, w, _ = frame.shape
            for lm in hand_landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

            # Display finger count
            cv2.putText(
                frame,
                f"Fingers: {fingers}",
                (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0),
                3
            )

    cv2.imshow("Hand Gesture System", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break


# ----------------------------
# Cleanup
# ----------------------------
cap.release()
cv2.destroyAllWindows()
