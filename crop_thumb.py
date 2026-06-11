import cv2
import numpy as np

img = cv2.imread('d:/魔方打乱识别/test_sessions/session_04f96f8f/diagnostics/frame_0000_detection.jpg')
# The bottom-right panel is at the bottom right.
# The image is let's say 2x2 collage.
h, w, _ = img.shape
panel = img[h//2:, w//2:]

# Let's just crop around the thumb on the orange face
# Orange face is on the left of the cube.
# Let's save a crop of the orange face to the artifacts directory
crop = panel[200:400, 100:300] # rough guess
cv2.imwrite('C:/Users/28973/.gemini/antigravity/brain/41a39763-0556-42ce-af26-bf0f73617a69/scratch/thumb_crop.jpg', panel)
