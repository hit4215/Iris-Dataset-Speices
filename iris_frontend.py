import streamlit as st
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

st.title("Iris Flower Classification")
df = pd.read_csv('IRIS.csv')
st.write(df.head())
st.write(df.tail())

x = df.drop(columns = 'species',axis = 1)
y = df['species']

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

x_train, x_test, y_train, y_test = train_test_split(x, y_encoded, test_size=0.20, random_state=42,stratify=y_encoded)

scaler = StandardScaler()
x_train_scaled  = scaler.fit_transform(x_train)
x_test_scaled  = scaler.fit_transform(x_test)

#load the saved model
model = keras.models.load_model('iris_ann_model.h5')

#predict function
def predict_iris(sepal_length, sepal_width, petal_length, petal_width):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    input_data_scaled = scaler.transform(input_data)
    prediction = model.predict(input_data_scaled)
    predicted_class = np.argmax(prediction, axis=1)
    species = encoder.inverse_transform(predicted_class)
    return species[0]
#user input
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.0)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.5)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2)
if st.button("Predict Species"):
    species = predict_iris(sepal_length, sepal_width, petal_length, petal_width)
    st.success(f"The predicted species is: {species}")

#python -m streamlit run iris_frontend.py