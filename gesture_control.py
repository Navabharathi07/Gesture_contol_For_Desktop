import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import os
import sys
import time

# Suppress TensorFlow & CUDA logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Initialize Mediapipe modules
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def main():
    # Initialize webcam
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW avoids driver conflicts
    if not cap.isOpened():
        print("❌ Error: Could not open camera.")
        sys.exit()

    # Set resolution safely
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Get screen size
    screen_w, screen_h = pyautogui.size()
    prev_x, prev_y = 0, 0
    smooth_factor = 0.3

    print("✅ Gesture Control started — Press ESC to quit safely.")

    with mp_hands.Hands(max_num_hands=1,
                        min_detection_confidence=0.7,
                        min_tracking_confidence=0.7) as hands:
        try:
            while True:
                success, frame = cap.read()
                if not success:
                    print("⚠️ Warning: Frame not captured.")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb_frame)

                if result.multi_hand_landmarks:
                    hand_landmarks = result.multi_hand_landmarks[0]
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    landmarks = hand_landmarks.landmark

                    tip_ids = [4, 8, 12, 16, 20]
                    fingers = []

                    # Thumb
                    if landmarks[tip_ids[0]].x < landmarks[tip_ids[0] - 1].x:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                    # Other fingers
                    for id in range(1, 5):
                        if landmarks[tip_ids[id]].y < landmarks[tip_ids[id] - 2].y:
                            fingers.append(1)
                        else:
                            fingers.append(0)

                    # Index fingertip position
                    index_x = int(landmarks[8].x * screen_w)
                    index_y = int(landmarks[8].y * screen_h)

                    # Smooth movement
                    curr_x = prev_x + (index_x - prev_x) * smooth_factor
                    curr_y = prev_y + (index_y - prev_y) * smooth_factor

                    total_fingers = fingers.count(1)

                    if total_fingers == 0:
                        cv2.putText(frame, "Stop", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                    elif total_fingers >= 4:
                        pyautogui.moveTo(curr_x, curr_y, duration=0)
                        cv2.putText(frame, "Move Mouse", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                    elif fingers[1] == 1 and sum(fingers) == 1:
                        pyautogui.click()
                        cv2.putText(frame, "Left Click", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

                    elif fingers[2] == 1 and sum(fingers) == 1:
                        pyautogui.rightClick()
                        cv2.putText(frame, "Right Click", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

                    prev_x, prev_y = curr_x, curr_y

                cv2.imshow("Gesture Control", frame)

                # Exit safely on ESC
                if cv2.waitKey(1) & 0xFF == 27:
                    print("\n👋 Exiting safely...")
                    break

        except KeyboardInterrupt:
            print("\n⚙️ Keyboard Interrupt detected. Cleaning up...")

        finally:
            # Ensure resources are released even after crash/exit
            cap.release()
            cv2.destroyAllWindows()
            time.sleep(0.5)
            print("✅ Camera released and windows closed safely.")

if __name__ == "__main__":
    main()
