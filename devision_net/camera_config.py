import cv2; import sys; print('OpenCV version:', cv2.__version__); print('Camera devices:'); 
for i in range(5):
    cap = cv2.VideoCapture(i)
    print(i, cap.isOpened())
    cap.release()