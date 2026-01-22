import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# ==========================================
# STEP 1: DATA LOADING & PROCESSING
# ==========================================
print("Loading and processing dataset...")

# Load the new FAOSTAT file
file_name = 'FAOSTAT_data_en_1-21-2026 (1).csv'
df_raw = pd.read_csv(file_name)

# Pivot the data from Long format to Wide format
# We want: Rows = Years, Columns = Items (Emissions Sources)
df = df_raw.pivot(index='Year', columns='Item', values='Value').reset_index()

# Fill any missing values with 0
df.fillna(0, inplace=True)

# Rename the main target column
# 'Pre- and post-production' represents the total emissions in this dataset
df.rename(columns={'Pre- and post-production': 'total_emission'}, inplace=True)

# Define the features we want to use (based on your new data)
features_to_keep = [
    'Year',
    'total_emission',                # TARGET (Y)
    'Fertilizers Manufacturing',     # Feature 1
    'Food Transport',                # Feature 2
    'Food Household Consumption',    # Feature 3
    'Food Retail',                   # Feature 4
    'Food Packaging',                # Feature 5
    'Agrifood Systems Waste Disposal', # Feature 6
    'Pesticides Manufacturing',      # Feature 7
    'Energy Use (Pre- and Post-Production)' # Feature 8
]

# Filter the dataframe
df = df[features_to_keep]
df.set_index('Year', inplace=True)

print("Data loaded successfully.")
print(df.head())

# Convert to numpy array
dataset = df.values
target_col_index = 0  # 'total_emission' is at index 0

# ==========================================
# STEP 2: DATA PREPROCESSING
# ==========================================
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

# Create sequences for Time Series (Lookback window)
def create_sequences(data, lookback=3):
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i:i+lookback])
        y.append(data[i+lookback, target_col_index]) # Predict only total_emission
    return np.array(X), np.array(y)

lookback = 3
X, y = create_sequences(scaled_data, lookback)

# Split into Train and Test (80% Train, 20% Test)
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

print(f"Training shape: {X_train.shape}, Testing shape: {X_test.shape}")

# ==========================================
# STEP 3: BUILD LSTM MODEL
# ==========================================
model = Sequential()

# LSTM Layer 1
model.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dropout(0.2))

# LSTM Layer 2
model.add(LSTM(units=50, return_sequences=False))
model.add(Dropout(0.2))

# Output Layer
model.add(Dense(units=1))

# Compile
optimizer = Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='mean_squared_error')

# ==========================================
# STEP 4: TRAINING
# ==========================================
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=4,
    validation_data=(X_test, y_test),
    verbose=1
)

# ==========================================
# STEP 5: PREDICTION & PLOTTING
# ==========================================
predictions = model.predict(X_test)

# Inverse Transform Logic
# We need a dummy array to inverse transform because the scaler expects all columns
dummy_array = np.zeros((len(predictions), dataset.shape[1]))
dummy_array[:, target_col_index] = predictions.flatten()
inverse_predictions = scaler.inverse_transform(dummy_array)[:, target_col_index]

dummy_array_y = np.zeros((len(y_test), dataset.shape[1]))
dummy_array_y[:, target_col_index] = y_test.flatten()
inverse_actuals = scaler.inverse_transform(dummy_array_y)[:, target_col_index]

# Plot
plt.figure(figsize=(12, 6))
plt.plot(inverse_actuals, label='Actual Emissions', color='blue', linewidth=2)
plt.plot(inverse_predictions, label='Predicted (LSTM)', color='red', linestyle='dashed', linewidth=2)
plt.title('Agricultural CO2 Emissions (India): Actual vs Predicted (LSTM)')
plt.xlabel('Time Steps (Test Data)')
plt.ylabel('Total Emissions (kt CO2 eq)')
plt.legend()
plt.grid(True)
plt.show()