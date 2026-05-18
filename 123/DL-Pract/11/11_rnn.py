### Experiment 11 : To design and implement a time series analysis and prediction system using RNN on the Google stock prices dataset.


### Step 1 : Import Required Libraries
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout

"""### Step 2 : Load Dataset"""

df = pd.read_csv("/content/GOOGL.csv", parse_dates=['Date'])
df = df.sort_values('Date')

df = df[['Close']]
df.head()

"""### Step 3 : Plot Original Data"""

plt.figure(figsize=(14,6))
plt.plot(df['Close'])
plt.title("Stock Close Price")
plt.xlabel("Time")
plt.ylabel("Price")
plt.show()

"""### Step 4 : Scale the Data"""

scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(df.values)

"""### Step 5 : Create Training Data"""

training_data_len = int(len(scaled_data) * 0.8)

train_data = scaled_data[:training_data_len]

x_train = []
y_train = []

for i in range(60, len(train_data)):
    x_train.append(train_data[i-60:i, 0])
    y_train.append(train_data[i, 0])

x_train = np.array(x_train)
y_train = np.array(y_train)

x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

"""### Step 6 : Build LSTM Model"""

model = Sequential()

model.add(LSTM(50, return_sequences=True, input_shape=(x_train.shape[1],1)))
model.add(Dropout(0.2))

model.add(LSTM(50))
model.add(Dropout(0.2))

model.add(Dense(25))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

"""### Step 7 : Train Model"""

model.fit(x_train, y_train, batch_size=32, epochs=10)

"""### Step 8 : Prepare Test Data"""

test_data = scaled_data[training_data_len - 60:]

x_test = []
y_test = df.values[training_data_len:]

for i in range(60, len(test_data)):
    x_test.append(test_data[i-60:i, 0])

x_test = np.array(x_test)

x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

"""### Step 9 : Predictions on test Data"""

predictions = model.predict(x_test)
predictions = scaler.inverse_transform(predictions)

"""### Step 10 : Plot Results"""

train = df[:training_data_len]
valid = df[training_data_len:]

valid["Predictions"] = predictions

plt.figure(figsize=(16,8))
plt.title("Stock Price Prediction")
plt.xlabel("Date")
plt.ylabel("Close Price")

plt.plot(train['Close'])
plt.plot(valid[['Close','Predictions']])

plt.legend(['Train','Actual','Predicted'])
plt.show()

"""### Step 11 : Model Accuracy (RMSE)"""

from sklearn.metrics import mean_squared_error
import math

rmse = math.sqrt(mean_squared_error(y_test, predictions))
print("RMSE:", rmse)