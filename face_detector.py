import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np
from tensorflow import keras

tf.compat.v1.enable_eager_execution()

names = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

model = keras.models.load_model('saved_model_tilsim_set_cnn5/')

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    if ret:
        face_rect = face_cascade.detectMultiScale(frame, minNeighbors = 7)
        
        for (x,y,w,h) in face_rect:
            gray = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (48,48), interpolation = cv2.INTER_AREA)
            A = np.array(resized)
            A = A/255.0
            A = A.reshape((1,48,48,1))
            cv2.imshow("face_detect", resized)
            res = model.predict_step(A)
            n_array = res.numpy()[0]

            if np.min(n_array) != np.max(n_array):
                print(names[np.argmax(n_array)])

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
        
cap.release()
cv2.destroyAllWindows()