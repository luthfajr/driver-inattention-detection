import cv2
import os
from datetime import datetime

# 1. Create the 'save' directory
folder_name = "save"
if not os.path.exists(folder_name):
    os.makedirs(folder_name)

cap = cv2.VideoCapture(0)

# 2. Set resolution (640 width)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

print("Started! Press SPACE to capture with timestamp, or ESC to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Horizontal flip
    frame = cv2.flip(frame, 1)
    
    cv2.imshow("Capture", frame)

    k = cv2.waitKey(1) & 0xFF
    if k == 27:      # ESC
        break
    elif k == 32:    # SPACE
        # 3. Generate timestamp: YearMonthDay_HourMinuteSecond_Microsecond
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] # Truncate to milliseconds
        img_name = os.path.join(folder_name, f"myimg_{timestamp}.jpg")
        
        cv2.imwrite(img_name, frame)
        print(f"Saved: {img_name}")

cap.release()
cv2.destroyAllWindows()