# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt

from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split 

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

names = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
dir = "tilsimDataset/tilsimDataset/"

X = []
Y = []

count = 0
for n in names:
  for filename in os.listdir(dir+n):
    image = cv2.imread(dir+n+"/"+filename)
    image = cv2.resize(image, (224,224), interpolation = cv2.INTER_AREA)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = np.repeat(image[..., np.newaxis], 3, -1)
    X.append(image)
    Y.append(names.index(n))
    count += 1

X_ = np.array(X)
Y_ = np.array(Y)
X_ = X_.astype('float32')
X_ = X_
X_ = X_.reshape((count,224,224,3))
print(X_.shape)
print(Y_.shape)

x,y = shuffle(X_, Y_, random_state = 42)

X_train = x
y_train = y

X_train, y_train
print(X_train.shape)


def preprocess_image_input(input_images):
  input_images = input_images.astype('float32')
  output_ims = tf.keras.applications.resnet50.preprocess_input(input_images)
  return output_ims

X_train = preprocess_image_input(X_train)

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
model.summary()


epochs = 20
batch_size = 8
history = model.fit(X_train, y_train, batch_size=batch_size, epochs=epochs, shuffle=True)


model.save("mymodel_resnet_tilsim_set_5.h5")

plt.plot(history.history['val_loss'], color='b', label="validation loss")
plt.title("Test Loss")
plt.xlabel("Number of Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

import seaborn as sns
from sklearn.metrics import confusion_matrix


model = define_compile_model()
model.load_weights("mymodel_resnet_tilsim_set_6.h5")


Y_pred = model.predict(X_train)

Y_pred_classes = np.argmax(Y_pred,axis = 1) 

Y_true = y_train
confusion_mtx = confusion_matrix(Y_true, Y_pred_classes) 
f,ax = plt.subplots(figsize=(8, 8))
sns.heatmap(confusion_mtx, annot=True, linewidths=0.01,cmap="Greens",linecolor="gray", fmt= '.1f',ax=ax,  xticklabels=names,  yticklabels=names)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()