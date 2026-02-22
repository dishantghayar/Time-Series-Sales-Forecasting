import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
import os

# ==============================
# 1. Load Data
# ==============================

df = pd.read_csv('data/sales.csv')

df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

sales_data = df[['Sales']].values

print("Total rows in dataset:", len(sales_data))

# ==============================
# 2. Scale Data
# ==============================

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(sales_data)

# ==============================
# 3. Create Sequences
# ==============================

X, y = [], []

window = 3   # Keep small for testing (increase later)

for i in range(window, len(scaled_data)):
    X.append(scaled_data[i-window:i])
    y.append(scaled_data[i])

X = np.array(X)
y = np.array(y)

# Ensure correct 3D shape for LSTM
X = X.reshape((X.shape[0], X.shape[1], 1))

print("X shape:", X.shape)
print("y shape:", y.shape)

# ==============================
# 4. Train-Test Split
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# ==============================
# 5. Build LSTM Model
# ==============================

model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1], X.shape[2])))
model.add(LSTM(50))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse')

# Early stopping (prevents overfitting)
early_stop = EarlyStopping(monitor='val_loss', patience=5)

# ==============================
# 6. Train Model
# ==============================

model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=8,
    validation_data=(X_test, y_test),
    callbacks=[early_stop]
)

# ==============================
# 7. Save Model
# ==============================

os.makedirs("models", exist_ok=True)
model.save("models/lstm_model.h5")

print("LSTM Model Saved Successfully!")