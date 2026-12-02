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

#%%

names = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
dir = "tilsimDataset/tilsimDataset/"

X = []
Y = []
count = 0

for n in names:
  for filename in os.listdir(dir+n):
    image = cv2.imread(dir+n+"/"+filename)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = cv2.resize(image, (48,48), interpolation = cv2.INTER_AREA)
    X.append(image)
    res = np.zeros(7)
    res[names.index(n)] = 1
    Y.append(res)
    count += 1

X_ = np.array(X)
Y_ = np.array(Y)
X_ = X_.astype('float32')
X_ = X_/255
X_ = X_.reshape((count,48,48,1))
print(X_.shape)
print(Y_.shape)

x,y = shuffle(X_, Y_, random_state = 42)

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.1, random_state=42)
X_train, X_val, y_train, y_val  = train_test_split(X_train, y_train, test_size=0.1, random_state=42)


X_train, y_train
print(X_train.shape)
print(X_val.shape)
print(X_test.shape)


train_datagen = ImageDataGenerator(
    rotation_range = 30,
    zoom_range = 0.2,
    horizontal_flip = True,
    fill_mode = 'nearest')

train_generator = train_datagen.flow(X_train,y_train,batch_size=8,shuffle=True)

plt.figure(figsize=(16, 16))
for X_batch, y_batch in train_generator:
    for i in range(0, 8):
        plt.subplot(2,4,i+1)
        plt.imshow(X_batch[i])
    plt.show()
    break






model = keras.Sequential()

# 1 - Convolution
model.add(layers.Conv2D(64,(3,3), padding='same', input_shape=(48, 48, 1)))
model.add(layers.BatchNormalization())
model.add(layers.Activation('relu'))
model.add(layers.MaxPooling2D(pool_size=(2, 2)))
model.add(layers.Dropout(0.25))

# 2nd Convolution layer
model.add(layers.Conv2D(128,(5,5), padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.Activation('relu'))
model.add(layers.MaxPooling2D(pool_size=(2, 2)))
model.add(layers.Dropout(0.25))

# 3rd Convolution layer
model.add(layers.Conv2D(512,(3,3), padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.Activation('relu'))
model.add(layers.MaxPooling2D(pool_size=(2, 2)))
model.add(layers.Dropout(0.25))

# 4th Convolution layer
model.add(layers.Conv2D(512,(3,3), padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.Activation('relu'))
model.add(layers.MaxPooling2D(pool_size=(2, 2)))
model.add(layers.Dropout(0.25))

# Flattening
model.add(layers.Flatten())

# Fully connected layer 1st layer
model.add(layers.Dense(256))
model.add(layers.BatchNormalization())
model.add(layers.Activation('relu'))
model.add(layers.Dropout(0.25))

# Fully connected layer 2nd layer
model.add(layers.Dense(512))
model.add(layers.BatchNormalization())
model.add(layers.Activation('relu'))
model.add(layers.Dropout(0.25))

model.add(layers.Dense(7, activation='softmax'))

print(model.summary())

opt = tf.keras.optimizers.Adam(learning_rate=0.0001)
model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])

checkpoint = ModelCheckpoint("model_weights_tilsim_set_cnn_very_new.h5", monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
callbacks = [checkpoint]

epochs = 100
batch_size = 250
history = model.fit(train_generator, batch_size=batch_size , epochs=epochs, validation_data = (X_val, y_val) ,callbacks = [callbacks],shuffle=True)


model.save("saved_model_tilsim_set_cnn5/")


plt.plot(history.history['val_loss'], color='b', label="validation loss")
plt.title("Test Loss")
plt.xlabel("Number of Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()


#%%

model = keras.models.load_model('saved_model_newconv2/')

#%%

# confusion matrix
import seaborn as sns
from sklearn.metrics import confusion_matrix

Y_pred = model.predict(x)
Y_pred_classes = np.argmax(Y_pred,axis = 1) 
Y_true = np.argmax(y, axis = 1) 
confusion_mtx = confusion_matrix(Y_true, Y_pred_classes) 
f,ax = plt.subplots(figsize=(8, 8))
sns.heatmap(confusion_mtx, annot=True, linewidths=0.01,cmap="Greens",linecolor="gray", fmt= '.1f',ax=ax,  xticklabels=names,  yticklabels=names)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()