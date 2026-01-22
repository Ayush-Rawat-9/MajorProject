import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, MultiHeadAttention, LayerNormalization, GlobalAveragePooling1D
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
# STEP 2: PREPROCESSING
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
# STEP 3: BUILD TRANSFORMER-LSTM MODEL
# ==========================================
input_layer = Input(shape=(X_train.shape[1], X_train.shape[2]))

# Transformer Block (Self-Attention)
attention = MultiHeadAttention(num_heads=2, key_dim=X_train.shape[2])(input_layer, input_layer)
attention = LayerNormalization(epsilon=1e-6)(attention + input_layer)

# LSTM Block
lstm_out = LSTM(units=64, return_sequences=False)(attention)
lstm_out = Dropout(0.2)(lstm_out)

# Output Block
output_layer = Dense(1)(lstm_out)

model = Model(inputs=input_layer, outputs=output_layer)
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
plt.plot(inverse_predictions, label='Predicted (Transformer-LSTM)', color='green', linestyle='dashed', linewidth=2)
plt.title('Agricultural CO2 Emissions (India): Hybrid Transformer-LSTM Forecast')
plt.xlabel('Time Steps')
plt.ylabel('Total Emissions (kt CO2 eq)')
plt.legend()
plt.grid(True)
plt.show()

# ==========================================
# STEP 6: FUTURE PREDICTION (ROLLING FORECAST)
# ==========================================
print("\n--- Generating Future Predictions ---")

# How many years do you want to predict?
n_future_years = 5 

# 1. Get the last sequence from the real data to start our predictions
# Shape: (1, lookback, num_features)
last_sequence = scaled_data[-lookback:]
current_sequence = last_sequence.reshape((1, lookback, dataset.shape[1]))

future_predictions = []

for i in range(n_future_years):
    # Predict the next step (returns a single scaled value)
    pred_scaled = model.predict(current_sequence, verbose=0)
    
    # Store the scaled prediction
    future_predictions.append(pred_scaled[0, 0])
    
    # Update the sequence for the NEXT prediction
    # We need to create a new row of features for the next year.
    # STRATEGY: 
    # - The 'Target' (col 0) is our new prediction.
    # - The 'Features' (cols 1-9) are unknown. We will assume they stay 
    #   constant (same as the last known year). *Alternatively, you could add a growth rate.*
    
    new_row = current_sequence[0, -1, :].copy() # Copy last row features
    new_row[target_col_index] = pred_scaled[0, 0] # Update target with prediction
    
    # Reshape new_row to (1, 1, num_features) to append
    new_row = new_row.reshape((1, 1, dataset.shape[1]))
    
    # Append new row, drop oldest row (Sliding Window)
    current_sequence = np.append(current_sequence[:, 1:, :], new_row, axis=1)

# --- INVERSE TRANSFORM TO GET REAL VALUES ---
# We need a dummy array to satisfy the scaler's shape requirement
dummy_array = np.zeros((len(future_predictions), dataset.shape[1]))
dummy_array[:, target_col_index] = future_predictions

# Inverse transform
real_future_values = scaler.inverse_transform(dummy_array)[:, target_col_index]

# --- PRINT RESULTS ---
last_year = df.index[-1] # The last year in your dataset (e.g., 2023)
print(f"\nFuture Predictions for {n_future_years} Years:")

for i, val in enumerate(real_future_values):
    year = last_year + 1 + i
    print(f"Year {year}: {val:.2f} kt CO2")

# --- PLOT FUTURE ---
# Combine historical and future data for a nice plot
years_hist = df.index
values_hist = df['total_emission'].values

years_future = np.arange(last_year + 1, last_year + 1 + n_future_years)

plt.figure(figsize=(12, 6))
plt.plot(years_hist, values_hist, label='Historical Data', color='blue')
plt.plot(years_future, real_future_values, label='Future Forecast', color='red', linestyle='dashed', marker='o')
plt.title(f'Future CO2 Emissions Prediction (Next {n_future_years} Years)')
plt.xlabel('Year')
plt.ylabel('Total Emissions (kt CO2 eq)')
plt.legend()
plt.grid(True)
plt.show()