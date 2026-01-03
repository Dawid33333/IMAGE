import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("lemon.jpg")

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
plt.imshow(img_rgb)
plt.axis("off")
plt.show()

h, w = img.shape[:2]
img_resized = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
img_rotated = cv2.rotate(img_gray, cv2.ROTATE_90_CLOCKWISE)

plt.imshow(img_rotated, cmap="gray")
plt.axis("off")
plt.show()

np.set_printoptions(threshold=200)
print(img_rotated)
print(img_rotated.shape)
print(img_rotated.dtype)
