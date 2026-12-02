import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np
from tensorflow import keras

tf.compat.v1.enable_eager_execution()

def preprocess_image_input(input_images):
    input_images = input_images.astype('float32')
    output_ims = tf.keras.applications.resnet50.preprocess_input(input_images)
    return output_ims

def feature_extractor(inputs):

    feature_extractor = tf.keras.applications.resnet.ResNet50(input_shape=(224, 224, 3),
                                                 include_top=False,
                                                 weights="imagenet")
    
    for layer in feature_extractor.layers[:]:
        layer.trainable = False
        
    res = feature_extractor(inputs)
        
    return res



def classifier(inputs):
    x = tf.keras.layers.GlobalAveragePooling2D()(inputs)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(512, activation="relu")(x)
    x = tf.keras.layers.Dropout(.2)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(.2)(x)
    x = tf.keras.layers.Dense(7, activation="softmax")(x)
    return x


def final_model(inputs):


    resnet_feature_extractor = feature_extractor(inputs)
    classification_output = classifier(resnet_feature_extractor)

    return classification_output


def define_compile_model():
  inputs = tf.keras.layers.Input(shape=(224,224,3))
  
  classification_output = final_model(inputs) 
  model = tf.keras.Model(inputs=inputs, outputs = classification_output)
 
  model.compile(optimizer='adam', 
                loss='sparse_categorical_crossentropy',
                metrics = ['accuracy'])
  
  return model


model = define_compile_model()
model.load_weights("mymodel_resnet_tilsim_set_6.h5")
model.summary()

names = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    if ret:
        face_rect = face_cascade.detectMultiScale(frame, minNeighbors = 7)
        
        for (x,y,w,h) in face_rect:
            img = frame[y:y+h, x:x+w]
            img = cv2.resize(img, (224,224), interpolation = cv2.INTER_AREA)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = np.repeat(img[..., np.newaxis], 3, -1)
            A = np.array(img)
            A = A.reshape((1,224,224,3))
            A = preprocess_image_input(A)
            cv2.imshow("face_detect", img)
            res = model.predict_step(A)
            n_array = res.numpy()[0]

            if np.min(n_array) != np.max(n_array):
                print(names[np.argmax(n_array)])
        

        
        
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
        
cap.release()
cv2.destroyAllWindows()