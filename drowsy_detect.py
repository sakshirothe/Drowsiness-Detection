import cv2
import pygame
import time

pygame.mixer.init()
pygame.mixer.music.load("alarm.mp3")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")

cap = cv2.VideoCapture(0)

closed_frames = 0
open_frames = 0

FPS = 30
CLOSED_THRESHOLD = FPS * 5.2   
OPEN_THRESHOLD = FPS * 3.5     

alarm_active = False

def start_alarm():
    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.play(-1)

def stop_alarm():
    if pygame.mixer.music.get_busy():
        pygame.mixer.music.stop()

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.2, 5)

    eyes_detected = False

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.15, 3)

        
        if len(eyes) >= 2:
            eyes_detected = True

        break

    if eyes_detected:
        open_frames += 1
        closed_frames = 0
    else:
        closed_frames += 1
        open_frames = 0

 
    if closed_frames > CLOSED_THRESHOLD and not alarm_active:
        alarm_active = True
        start_alarm()

   
    if alarm_active and open_frames > OPEN_THRESHOLD:
        alarm_active = False
        stop_alarm()

   
    msg = "DROWSY!" if alarm_active else "Monitoring..."
    color = (0, 0, 255) if alarm_active else (0, 255, 0)
    cv2.putText(frame, msg, (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)

    cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

stop_alarm()
cap.release()
cv2.destroyAllWindows()
