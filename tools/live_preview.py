# tools/live_preview.py
import cv2
import numpy as np
import time

# ---- MediaPipe face detection ----
try:
    import mediapipe as mp
    mp_face = mp.solutions.face_detection
except Exception as e:
    mp_face = None
    print("[WARN] mediapipe import failed:", e)

def draw_grid(frame, color=(255, 255, 255), thickness=1, alpha=0.5):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    x1 = w // 3; x2 = 2 * w // 3
    y1 = h // 3; y2 = 2 * h // 3
    for x in (x1, x2):
        cv2.line(overlay, (x, 0), (x, h), color, thickness)
    for y in (y1, y2):
        cv2.line(overlay, (0, y), (w, y), color, thickness)
    margin = int(0.05 * min(w, h))
    cv2.rectangle(overlay, (margin, margin), (w - margin, h - margin), color, thickness)
    return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

def put_text(frame, text, org=(10, 30), color=(50, 220, 50)):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

def lighting_status(b_mean):
    if b_mean < 60:    return "Dim",  (0, 0, 255)
    if b_mean > 200:   return "Over", (0,165,255)
    return "OK",       (50,220,50)

def analyze_lighting(frame, roi=None):
    """
    If roi=(x1,y1,x2,y2) is provided, compute brightness on that region,
    else on full frame.
    """
    if roi is not None:
        x1,y1,x2,y2 = roi
        x1=max(0,x1); y1=max(0,y1)
        x2=min(frame.shape[1],x2); y2=min(frame.shape[0],y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            crop = frame
    else:
        crop = frame
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    b_mean = int(v.mean())
    status, color = lighting_status(b_mean)
    return status, color, b_mean

def suggest_headroom(h, y_top_px):
    """
    y_top_px: pixel y of the top of head/face box.
    We target ~8% headroom (space above head).
    """
    headroom_px = max(0, y_top_px)
    target = 0.08 * h
    tolerance = 0.03 * h  # +/-3%
    delta = headroom_px - target
    if abs(delta) <= tolerance:
        return "Headroom: good", (50,220,50)
    if delta < -tolerance:
        # too little space above head -> raise headroom -> tilt camera UP
        return "Tilt camera UP ~5° (more space above head)", (0,165,255)
    else:
        # too much space above head -> tilt camera DOWN
        return "Tilt camera DOWN ~5° (less empty space above)", (0,165,255)

def suggest_horizontal(w, face_cx):
    """
    Keep roughly centered for teleprompter; allow +-8% tolerance.
    """
    center = w / 2
    dx = face_cx - center
    tol = 0.08 * w
    if abs(dx) <= tol:
        return "Centering: good", (50,220,50)
    if dx < -tol:
        return "Move slightly RIGHT (or shift camera left)", (0,165,255)
    else:
        return "Move slightly LEFT (or shift camera right)", (0,165,255)

def main(cam_index=0, width=1280, height=720):
    cap = cv2.VideoCapture(cam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera index", cam_index); return 1

    show_grid = True
    show_info = True
    show_face = True

    fps_t0 = time.time(); frames = 0; fps = 0.0

    fd = None
    if mp_face is not None:
        fd = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    else:
        print("[WARN] Face detection disabled (mediapipe missing). Run: pip install mediapipe")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] Empty frame; retrying..."); time.sleep(0.05); continue
        frames += 1
        if frames % 10 == 0:
            t1 = time.time(); fps = 10.0 / (t1 - fps_t0 + 1e-6); fps_t0 = t1

        h, w = frame.shape[:2]

        # Lighting on full frame first
        status, color, b_mean = analyze_lighting(frame)

        # Face detection
        face_roi = None
        face_cx = None
        y_top_px = None
        if fd is not None:
            # mediapipe expects RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = fd.process(rgb)
            if res.detections:
                # Take the highest score detection
                det = max(res.detections, key=lambda d: d.score[0] if d.score else 0)
                bb = det.location_data.relative_bounding_box
                # Convert to pixel coords; clamp
                x = max(0, int(bb.xmin * w))
                y = max(0, int(bb.ymin * h))
                ww = max(1, int(bb.width * w))
                hh = max(1, int(bb.height * h))
                x2 = min(w - 1, x + ww)
                y2 = min(h - 1, y + hh)

                face_roi = (x, y, x2, y2)
                face_cx = x + ww // 2
                y_top_px = y

                if show_face:
                    cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 255), 2)
                    cv2.circle(frame, (face_cx, y + hh // 8), 3, (0, 255, 255), -1)

                # Lighting within face ROI (more relevant)
                status, color, b_mean = analyze_lighting(frame, roi=face_roi)

        # Draw grid last so it stays visible
        if show_grid:
            frame = draw_grid(frame)

        # HUD
        put_text(frame, f"Lighting: {status} (V~{b_mean})", (10, 90), color)
        if show_info:
            put_text(frame, f"FPS: {fps:.1f}", (10, 30))
            put_text(frame, "q/ESC: quit | g: grid | i: info | f: face box", (10, 60), (200, 200, 200))

        # Suggestions
        if y_top_px is not None:
            msg, c = suggest_headroom(h, y_top_px)
            put_text(frame, msg, (10, 120), c)
        if face_cx is not None:
            msg2, c2 = suggest_horizontal(w, face_cx)
            put_text(frame, msg2, (10, 150), c2)

        cv2.imshow("CreatorCopilot - Live Preview", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')): break
        elif key == ord('g'): show_grid = not show_grid
        elif key == ord('i'): show_info = not show_info
        elif key == ord('f'): show_face = not show_face

    cap.release(); cv2.destroyAllWindows(); return 0

if __name__ == "__main__":
    import sys
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    raise SystemExit(main(idx))

