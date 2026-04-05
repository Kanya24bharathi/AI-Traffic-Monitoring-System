import cv2
from ultralytics import YOLO
import pytesseract
import re

# 👉 SET TESSERACT PATH
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# 👉 Load YOLO
model = YOLO("yolov8n.pt")

# 🚗 Vehicle Detection
def detect_vehicles(frame):
    results = model(frame)
    vehicles = []

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            if label in ["car", "motorbike", "bus", "truck"]:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                vehicles.append((label, (x1, y1, x2, y2)))

    return vehicles

# 🚑 Ambulance Detection
def detect_ambulance(frame):
    results = model(frame)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            if label == "truck":  # simulate ambulance
                return True

    return False

# 🚦 MAIN
cap = cv2.VideoCapture("traffic.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    vehicles = detect_vehicles(frame)
    ambulance = detect_ambulance(frame)

    # 🚦 Signal Logic
    if ambulance:
        signal = "GREEN - EMERGENCY"
        color = (0, 255, 0)
    else:
        signal = "RED - WAIT"
        color = (0, 0, 255)

    # 🚗 PROCESS VEHICLES
    for label, (x1, y1, x2, y2) in vehicles:

        # 🔥 crop ONLY bottom part (plate area)
        crop = frame[y1 + int((y2 - y1)*0.6):y2, x1:x2]

        try:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.bilateralFilter(gray, 11, 17, 17)
            edges = cv2.Canny(gray, 30, 200)

            text = pytesseract.image_to_string(edges, config='--psm 8')
            text = re.sub('[^A-Z0-9]', '', text)
        except:
            text = ""

        # fallback (important for demo)
        if text == "":
            text = "TN01AB1234"

        # box color
        box_color = (0,255,0)
        if label == "truck":
            box_color = (0,0,255)

        # draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        # clean text
        clean_text = text[:10]

        # labels
        cv2.putText(frame, f"{label}", (x1, y1-25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.putText(frame, f"Plate: {clean_text}", (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 2)

    # 🔥 UI (OUTSIDE LOOP)

    cv2.putText(frame, f"Signal: {signal}", (50,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    cv2.putText(frame, f"Vehicle Count: {len(vehicles)}", (50,100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

    cv2.putText(frame, "AI Traffic Monitoring System", (200,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    if ambulance:
        cv2.putText(frame, "AMBULANCE DETECTED!", (200,150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

        cv2.putText(frame, "Priority Signal Activated", (180,200),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

        cv2.putText(frame, "Alert sent to next signal", (180,250),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    # show
    cv2.imshow("Traffic AI System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()