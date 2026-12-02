# it is trained with FER2013 dataset
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np
from tensorflow import keras

#tf.compat.v1.enable_eager_execution()

names = ["anger", "contempt", "disgust", "fear", "happy", "sadness", "surprise"]

model = keras.models.load_model("mymodel_oldset_resnet.h5")

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    if ret:
        face_rect = face_cascade.detectMultiScale(frame, minNeighbors = 7)
        
        for (x,y,w,h) in face_rect:
            #cv2.rectangle(frame, (x,y), (x+w, y+h), (255,255,255), 10)
            img = frame[y:y+h, x:x+w]
            resized = cv2.resize(img, (224,224), interpolation = cv2.INTER_AREA)
            A = np.array(resized, dtype=np.float32)
            A = A/255.0;
            A = A.reshape((1,224,224,3))
            cv2.imshow("face_detect", resized)
            
            res = model.predict_step(A)
            #i = tf.math.argmax(res)
            #print(i)
            #n_array = res.numpy()[0]
            print(res)
            #print(n_array)
            #if np.min(n_array) != np.max(n_array):
            #    print(names[np.argmax(n_array)])
        
        #cv2.imshow("face detect", frame)
        
        
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
        
cap.release()
cv2.destroyAllWindows()