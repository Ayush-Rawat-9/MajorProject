import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.optimizers import Adam

# ==========================================
# STEP 1: DATA LOADING & PROCESSING
# ==========================================
print("Loading and processing dataset...")

file_name = 'FAOSTAT_data_en_1-21-2026 (1).csv'
df_raw = pd.read_csv(file_name)

# Pivot to Wide Format
df = df_raw.pivot(index='Year', columns='Item', values='Value').reset_index()
df.fillna(0, inplace=True)
df.rename(columns={'Pre- and post-production': 'total_emission'}, inplace=True)

features_to_keep = [
    'Year', 'total_emission', 'Fertilizers Manufacturing', 'Food Transport',
    'Food Household Consumption', 'Food Retail', 'Food Packaging',
    'Agrifood Systems Waste Disposal', 'Pesticides Manufacturing',
    'Energy Use (Pre- and Post-Production)'
]

df = df[features_to_keep]
df.set_index('Year', inplace=True)
dataset = df.values
target_col_index = 0

# ==========================================
# STEP 2: DATA PREPROCESSING
# ==========================================
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

def create_sequences(data, lookback=3):
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i:i+lookback])
        y.append(data[i+lookback, target_col_index])
    return np.array(X), np.array(y)

lookback = 3
X, y = create_sequences(scaled_data, lookback)

train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# ==========================================
# STEP 3: BUILD HYBRID CNN-LSTM MODEL
# ==========================================
model = Sequential()

# CNN Layer (Feature Extraction)
# Filters=64, Kernel Size=2 (looks at 2 steps at a time)
model.add(Conv1D(filters=64, kernel_size=2, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(MaxPooling1D(pool_size=1)) # Pooling to reduce dimensionality (optional here due to short sequence)

# LSTM Layer (Sequence Learning)
model.add(LSTM(units=50, return_sequences=False))
model.add(Dropout(0.2))

# Output Layer
model.add(Dense(units=1))

model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')

# ==========================================
# STEP 4: TRAINING
# ==========================================
model.fit(X_train, y_train, epochs=100, batch_size=4, validation_data=(X_test, y_test), verbose=1)

# ==========================================
# STEP 5: VISUALIZATION
# ==========================================
predictions = model.predict(X_test)

dummy_array = np.zeros((len(predictions), dataset.shape[1]))
dummy_array[:, target_col_index] = predictions.flatten()
inverse_predictions = scaler.inverse_transform(dummy_array)[:, target_col_index]

dummy_array_y = np.zeros((len(y_test), dataset.shape[1]))
dummy_array_y[:, target_col_index] = y_test.flatten()
inverse_actuals = scaler.inverse_transform(dummy_array_y)[:, target_col_index]

plt.figure(figsize=(12, 6))
plt.plot(inverse_actuals, label='Actual Emissions', color='blue', linewidth=2)
plt.plot(inverse_predictions, label='Predicted (CNN-LSTM)', color='purple', linestyle='dashed', linewidth=2)
plt.title('Agricultural CO2 Emissions (India): Hybrid CNN-LSTM Forecast')
plt.xlabel('Time Steps')
plt.ylabel('Total Emissions (kt CO2 eq)')
plt.legend()
plt.grid(True)
plt.show()