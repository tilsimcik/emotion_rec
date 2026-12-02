# -*- coding: utf-8 -*-
"""
Created on Mon May  2 20:09:33 2022

@author: tilsi
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import cv2

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

df = pd.read_csv("icml_face_data.csv")
train = df.loc[df[' Usage'] == "Training"]
train_label = np.array(train['emotion'])
private_test = df.loc[df[' Usage'] == "PrivateTest"]
private_test_label = np.array(private_test['emotion'])
public_test = df.loc[df[' Usage'] == "PublicTest"]
public_test_label = np.array(public_test['emotion'])

#%%

arr = train.iloc[:,2]
n_array_train = np.zeros((28709,48,48,1))
n_array_train_label = []
n_array_private_test_label = []
n_array_public_test_label = []

for i in range(len(arr)):
    arr_ = arr[i].split()
    arr_ = np.array(arr_, dtype=np.uint8)
    
    norm = np.linalg.norm(arr_)
    if norm != 0: arr_ = arr_/norm
    else:  arr_ = arr_/0.001

    arr_ = arr_.reshape((48,48,1))
    tmp_arr = np.zeros(7)
    tmp_arr[train_label[i]] = 1
    n_array_train_label.append(tmp_arr)
    n_array_train[i] = arr_
    
arr = private_test.loc[:,' pixels']
arr = arr.reset_index()
arr = arr.drop(columns=["index"])
n_array_private_test = np.zeros((3589,48,48,1))
arr = arr.iloc[:,0]

for i in range(len(arr)):
    arr_ = arr[i].split()
    arr_ = np.array(arr_, dtype=np.uint8)
    
    norm = np.linalg.norm(arr_)
    if norm != 0: arr_ = arr_/norm
    else:  arr_ = arr_/0.001
    
    arr_ = arr_.reshape((48,48,1))
    tmp_arr = np.zeros(7)
    tmp_arr[private_test_label[i]] = 1
    n_array_private_test_label.append(tmp_arr)
    n_array_private_test[i] = arr_
    
arr = public_test.loc[:, ' pixels']
arr = arr.reset_index()
arr = arr.drop(columns=["index"])
n_array_public_test = np.zeros((3589,48,48,1))
arr = arr.iloc[:,0]

for i in range(len(arr)):
    arr_ = arr[i].split()
    arr_ = np.array(arr_, dtype=np.uint8)
    
    norm = np.linalg.norm(arr_)
    if norm != 0: arr_ = arr_/norm
    else:  arr_ = arr_/0.001
    
    arr_ = arr_.reshape((48,48,1))
    tmp_arr = np.zeros(7)
    tmp_arr[public_test_label[i]] = 1
    n_array_public_test_label.append(tmp_arr)
    n_array_public_test[i] = arr_


n_array_train_label = np.array(n_array_train_label)
n_array_private_test_label = np.array(n_array_private_test_label)
n_array_public_test_label = np.array(n_array_public_test_label)
#%%

# for data augmentation, it rotates, resizes and flips images
train_datagen = ImageDataGenerator(
    rotation_range = 20,
    zoom_range = 0.2,
    horizontal_flip = True,
    fill_mode = 'nearest')

train_generator = train_datagen.flow(n_array_train,n_array_train_label,batch_size=8,shuffle=True)

#example images from train generator
plt.figure(figsize=(16, 16))
for X_batch, y_batch in train_generator:
    for i in range(0, 8):
        plt.subplot(2,4,i+1)
        plt.imshow(X_batch[i])
    plt.show()
    break

# creating model

model = keras.Sequential()
model.add(layers.Conv2D(filters = 8, kernel_size = (5,5), padding = 'Same', 
                 activation ='relu', input_shape = (48,48,1)))
model.add(layers.MaxPool2D(pool_size=(2,2)))
model.add(layers.Dropout(0.2))
model.add(layers.Conv2D(filters = 16, kernel_size = (3,3),padding = 'Same', 
                 activation ='relu'))
model.add(layers.MaxPool2D(pool_size=(2,2)))
model.add(layers.Dropout(0.2))
model.add(layers.Flatten())
model.add(layers.Dense(256, activation = "relu"))
model.add(layers.Dropout(0.25))
model.add(layers.Dense(128, activation = "relu"))
model.add(layers.Dropout(0.25))
model.add(layers. Dense(7, activation = "softmax"))

# Define the optimizer
optimizer = keras.optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999)

model.compile(optimizer = optimizer , loss = "categorical_crossentropy", metrics=["accuracy"])

model.summary()

# train etme esnasında aşağıdakiler uygulanıyor. 

es = EarlyStopping(
    monitor='val_accuracy', min_delta=0.0001, patience=10, verbose=2,
    mode='max', baseline=None, restore_best_weights=True
)
lr = ReduceLROnPlateau(
    monitor='val_accuracy', factor=0.1, patience=5, verbose=2,
    mode='max', min_delta=1e-5, cooldown=0, min_lr=0
)

callbacks = [lr]

epochs = 100
batch_size = 250
history = model.fit(train_generator, batch_size=batch_size , epochs=epochs, validation_data = (n_array_private_test, n_array_private_test_label), callbacks = [callbacks],shuffle=True)

#%% Plot the loss and accuracy curves for training and validation 
plt.plot(history.history['val_loss'], color='b', label="validation loss")
plt.title("Test Loss")
plt.xlabel("Number of Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()


#%%
cv2.imshow('window',arr)

cv2.waitKey(0) # waits until a key is pressed
cv2.destroyAllWindows() # destroys the window showing image


#%% using pre-trained resnet model

def preprocess_image_input(input_images):
  input_images = input_images.astype('float32')
  output_ims = tf.keras.applications.resnet50.preprocess_input(input_images)
  return output_ims

train_X = n_array_train #preprocess_image_input(n_array_train)
valid_X = n_array_private_test  #preprocess_image_input(n_array_private_test)

#%%
train_X = train_X.reshape((28709, 48, 48))
print(train_X.shape)  # (64, 224, 224)
rgb_batch = np.repeat(train_X[..., np.newaxis], 3, -1)
print(rgb_batch.shape)  # (64, 224, 224, 3)

#%%

valid_X = valid_X.reshape((3589, 48, 48))
print(train_X.shape)  # (64, 224, 224)
rgb_batch_valid = np.repeat(train_X[..., np.newaxis], 3, -1)
print(rgb_batch_valid.shape)  # (64, 224, 224, 3)


#%%
'''
Feature Extraction is performed by ResNet50 pretrained on imagenet weights. 
Input size is 224 x 224.
'''
def feature_extractor(inputs):

  feature_extractor = tf.keras.applications.resnet.ResNet50(input_shape=(224, 224, 3),
                                               include_top=False,
                                               weights='imagenet')(inputs)
  return feature_extractor


'''
Defines final dense layers and subsequent softmax layer for classification.
'''
def classifier(inputs):
    x = tf.keras.layers.GlobalAveragePooling2D()(inputs)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(1024, activation="relu")(x)
    x = tf.keras.layers.Dense(512, activation="relu")(x)
    x = tf.keras.layers.Dense(7, activation="softmax", name="classification")(x)
    return x

'''
Since input image size is (32 x 32), first upsample the image by factor of (7x7) to transform it to (224 x 224)
Connect the feature extraction and "classifier" layers to build the model.
'''
def final_model(inputs):

    resize = tf.keras.layers.experimental.preprocessing.Resizing(224,224)(inputs)

    resnet_feature_extractor = feature_extractor(resize)
    classification_output = classifier(resnet_feature_extractor)

    return classification_output

'''
Define the model and compile it. 
Use Stochastic Gradient Descent as the optimizer.
Use Sparse Categorical CrossEntropy as the loss function.
'''
def define_compile_model():
  inputs = tf.keras.layers.Input(shape=(48,48,3))
  
  classification_output = final_model(inputs) 
  model = tf.keras.Model(inputs=inputs, outputs = classification_output)
 
  model.compile(optimizer='SGD', 
                loss='sparse_categorical_crossentropy',
                metrics = ['accuracy'])
  
  return model


model = define_compile_model()

model.summary()


# this will take around 20 minutes to complete
EPOCHS = 4
history = model.fit(rgb_batch, n_array_train_label, epochs=EPOCHS, validation_data = (valid_X, n_array_private_test_label), batch_size=64)


#%%











