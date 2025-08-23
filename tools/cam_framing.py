import cv2
import mediapipe as mp

mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

# thresholds (tune these)
TOP_MARGIN = 0.25   # 25% from top of frame
BOTTOM_MARGIN = 0.75
LEFT_MARGIN = 0.25
RIGHT_MARGIN = 0.75

cap = cv2.VideoCapture(0)

with mp_face.FaceDetection(min_detection_confidence=0.6) as face_detector:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # flip for selfie view
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detector.process(rgb)

        guidance = ""

        if results.detections:
            # take first face
            detection = results.detections[0]
            box = detection.location_data.relative_bounding_box
            x = int(box.xmin * w)
            y = int(box.ymin * h)
            ww = int(box.width * w)
            hh = int(box.height * h)
            cx, cy = x + ww // 2, y + hh // 2

            # draw box
            cv2.rectangle(frame, (x, y), (x+ww, y+hh), (0, 255, 0), 2)

            # give guidance
            if cy < h * TOP_MARGIN:
                guidance = "Tilt camera DOWN ~5°"
            elif cy > h * BOTTOM_MARGIN:
                guidance = "Tilt camera UP ~5°"
            elif cx < w * LEFT_MARGIN:
                guidance = "Move RIGHT a bit"
            elif cx > w * RIGHT_MARGIN:
                guidance = "Move LEFT a bit"
            else:
                guidance = "Framing looks good ✅"

        cv2.putText(frame, guidance, (30, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 2)

        cv2.imshow("Framing Assistant", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
            break

cap.release()
cv2.destroyAllWindows()


