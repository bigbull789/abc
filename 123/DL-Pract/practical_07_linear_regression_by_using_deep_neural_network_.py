# -*- coding: utf-8 -*-
"""Practical_07_Linear regression by using Deep Neural network..ipynb


Practical: Linear regression by using Deep Neural network: Implement Boston housing price prediction
problem by Linear regression using Deep Neural network. Use Boston House price prediction dataset.
"""

!pip install tensorflow

# Step 1: Import Libraries
import numpy as np
from tensorflow.keras.datasets import boston_housing
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Step 2: Load Boston Housing Dataset
(X_train, y_train), (X_test, y_test) = boston_housing.load_data()
print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Step 3: Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 4: Build Deep Neural Network Model
model = Sequential([
    Dense(64, activation='relu', input_shape=(13,)),
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),

    # Output layer for regression
    Dense(1)

])

# Step 5: Compile Model
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# Step 6: Model Summary
model.summary()

# Step 7: Train Model
history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)

# Step 8: Predict on Test Data
y_pred = model.predict(X_test)

# Step 9: Evaluation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("MSE :", mse)
print("RMSE :", rmse)
print("MAE :", mae)
print("R2 Score :", r2)

# Step 10: Compare Actual vs Predicted
print("\nActual Price    Predicted Price")

for i in range(10):
    print(y_test[i], "        ", y_pred[i][0])


# Step 10: Plot Training Graphs
import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.title("Boston Housing Loss Graph")
plt.xlabel("Epochs")
plt.ylabel("MSE Loss")

plt.legend()

plt.show()