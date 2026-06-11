import cv2, numpy as np, sys
sys.path.append('d:/魔方打乱识别/God-s_EYE-color-aware-solver')

cap = cv2.VideoCapture('d:/魔方打乱识别/test video/测试样本.mp4')
ret, frame = cap.read()
cap.release()

pts = [np.array([474.29, 584.63]), np.array([280.38, 420.24])]
for pt in pts:
    cv2.circle(frame, (int(pt[0]), int(pt[1])), 10, (0, 0, 255), -1)

cv2.imwrite('d:/魔方打乱识别/frame0_centers.jpg', frame)
print("Image saved!")
