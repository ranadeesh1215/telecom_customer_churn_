import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

import tensorflow as tf
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import EarlyStopping

import joblib

import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv(r"C:\Users\ranad\OneDrive\Desktop\DATA AI ML\deep\telecom_churn\WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Dataset shape:", df.shape)

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'],errors='coerce')

df = df.dropna()

X = df.drop(['customerID', 'Churn'], axis=1)
y = df['Churn']
print("X shape:", X.shape)
print("y shape:", y.shape)

y = y.map({'No': 0,'Yes': 1})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

cat_cols = X_train.select_dtypes(include='str').columns
num_cols = X_train.select_dtypes(exclude='object').columns

encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
X_train_cat = encoder.fit_transform(X_train[cat_cols])
X_test_cat = encoder.transform(X_test[cat_cols])

scaler = StandardScaler()
X_train_num = scaler.fit_transform(X_train[num_cols])
X_test_num = scaler.transform(X_test[num_cols])

X_train_final = np.hstack([X_train_num,X_train_cat])
X_test_final = np.hstack([X_test_num,X_test_cat])
print("\nFinal training shape:", X_train_final.shape)
print("Final testing shape:", X_test_final.shape)

model = Sequential()
model.add(Input(shape=(X_train_final.shape[1],)))
model.add(Dense(64, activation='relu')),
model.add(Dense(32, activation='relu')),
model.add(Dense(1, activation='sigmoid'))
model.summary()

model.compile(optimizer='adam',loss='binary_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

history = model.fit(X_train_final, y_train, epochs=30, batch_size=32, validation_split=0.2, callbacks=[early_stop])

y_pred_probability = model.predict(X_test_final)
y_pred = (y_pred_probability >= 0.5).astype(int)

accuracy = accuracy_score(y_test,y_pred)
cm = confusion_matrix(y_test,y_pred)
cr = classification_report(y_test,y_pred)
print(f" accuracy_score : {accuracy}\n confusion_matrix :\n {cm} \n classification_report :\n{cr}")

model.save("telecom_churn_ann.keras")
joblib.dump(encoder, "telecom_encoder.pkl")
joblib.dump(scaler, "telecom_scaler.pkl")
joblib.dump({"cat_cols":list(cat_cols), "num_cols":list(num_cols)}, "telecom_columns.pkl")

print("Model training completed")
print("Model and Preprocessings are saved successfully")
