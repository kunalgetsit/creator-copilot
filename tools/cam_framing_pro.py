import cv2
import mediapipe as mp

mp_face = mp.solutions.face_detection

# Grid styles
GRID_NONE = 0
GRID_RULE_OF_THIRDS = 1
GRID_CENTER_CROSS = 2
grid_mode = GRID_RULE_OF_THIRDS

def draw_grid(frame, mode):
    h, w, _ = frame.shape
    color = (200, 200, 200)
    thickness = 1

    if mode == GRID_RULE_OF_THIRDS:
        # vertical lines
        cv2.line(frame, (w//3, 0), (w//3, h), color, thickness)
        cv2.line(frame, (2*w//3, 0), (2*w//3, h), color, thickness)
        # horizontal lines
        cv2.line(frame, (0, h//3), (w, h//3), color, thickness)
        cv2.line(frame, (0, 2*h//3), (w, 2*h//3), color, thickness)

    elif mode == GRID_CENTER_CROSS:
        cv2.line(frame, (w//2, 0), (w//2, h), color, thickness)
        cv2.line(frame, (0, h//2), (w, h//2), color, thickness)


def get_guidance(cx, cy, w, h):
    # margins tuned for framing
    top_margin = h * 0.25
    bottom_margin = h * 0.75
    left_margin = w * 0.25
    right_margin = w * 0.75

    if cy < top_margin:
        return "Tilt Down"
    elif cy > bottom_margin:
        return "Tilt Up"
    elif cx < left_margin:
        return "Move Right"
    elif cx > right_margin:
        return "Move Left"
    else:
        return "Framing looks good ✅"


cap = cv2.VideoCapture(0)

with mp_face.FaceDetection(min_detection_confidence=0.6) as face_detector:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detector.process(rgb)

        guidance = "No face detected"

        if results.detections:
            detection = results.detections[0]
            box = detection.location_data.relative_bounding_box
            x = int(box.xmin * w)
            y = int(box.ymin * h)
            ww = int(box.width * w)
            hh = int(box.height * h)
            cx, cy = x + ww // 2, y + hh // 2

            cv2.rectangle(frame, (x, y), (x+ww, y+hh), (0, 255, 0), 2)
            guidance = get_guidance(cx, cy, w, h)

        # draw grid
        draw_grid(frame, grid_mode)

        # modern font
        cv2.putText(frame, guidance, (30, 40),
                    cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Framing Assistant (press G to toggle grid, ESC to quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key == ord('g'):
            # toggle grid mode
            grid_mode = (grid_mode + 1) % 3

cap.release()
cv2.destroyAllWindows()

