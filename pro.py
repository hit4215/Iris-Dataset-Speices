import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.linear_model import Perceptron
from tensorflow.keras import layers
from tensorflow.keras.utils import to_categorical
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from keras.models import Sequential

df = pd.read_csv('IRIS.csv')
print(df.head())
print(df['species'].value_counts())

x = df.drop(columns = 'species',axis = 1)
y = df['species']

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
print(y_encoded)

x_train, x_test, y_train, y_test = train_test_split(x, y_encoded, test_size=0.20, random_state=42,stratify=y_encoded)

scaler = StandardScaler()
x_train_scaled  = scaler.fit_transform(x_train)
x_test_scaled  = scaler.fit_transform(x_test)

#first model perceptron
per = Perceptron(max_iter = 1000,random_state=42)
per.fit(x_train_scaled,y_train)
y_pred_per = per.predict(x_test_scaled)

print(accuracy_score(y_test,y_pred_per) * 100)

#seconde model to ann hidden layer model ko
#one hot encoding add three columns for three classes
y_train_cat = to_categorical(y_train,num_classes = 3)
y_test_cat = to_categorical(y_test,num_classes = 3)

model = Sequential([
    layers.Dense(16,input_dim=4,activation='relu'),
    layers.Dense(8,activation='relu'),
    layers.Dense(3,activation='softmax')
])
model.compile(optimizer='adam',loss='categorical_crossentropy',metrics = ['accuracy'])
history = model.fit(x_train_scaled,y_train_cat,epochs=100,batch_size=8,validation_split=0.2,verbose=1)

#final accuracy of last layer of model
loss,acc = model.evaluate(x_test_scaled,y_test_cat,verbose=1)
print(acc * 100)

# plt.plot(history.history['accuracy'],label = 'Train Accuracy')
# plt.plot(history.history['val_accuracy'])
# plt.legend(['Train Accuracy','Validation Accuracy'])
# plt.show()

#model.save('iris_ann_model.h5')




