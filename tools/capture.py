python path/to/organize.py
import cv2
cap=cv2.VideoCapture(0)
ok,frame=cap.read()
print("CAPTURE_OK:",ok," SHAPE:",None if frame is None else frame.shape)
cap.release()
PY
