import cv2
import sys

video_path = sys.argv[1]
output_path = sys.argv[2]

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print(f"Error opening video {video_path}")
    sys.exit(1)

ret, frame = cap.read()
if ret:
    cv2.imwrite(output_path, frame)
    print(f"Successfully wrote first frame to {output_path}")
else:
    print("Failed to read the first frame")
cap.release()
