import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# ==========================================
# STEP 1: DATA LOADING 
# ==========================================
print("Loading dataset...")
# Load your actual downloaded file
df_raw = pd.read_csv('Agrofood_co2_emission.csv') 

# FILTER FOR INDIA
# The dataset uses 'India' in the 'Area' column
df = df_raw[df_raw['Area'] == 'India'].copy()

# Sort by Year to ensure time order (Crucial for Time Series)
df = df.sort_values(by='Year')

# DEFINE FEATURES based on your available columns
# We put 'total_emission' FIRST so it is easy to track (Index 0)
features_to_keep = [
    'Year', 
    'total_emission',              # Target Variable
    'Average Temperature °C',      # Climate Factor
    'Rice Cultivation',            # Crop Factor
    'Manure Management',           # Proxy for Cattle/Fertilizer
    'Urban population'             # Demographic Factor
]

# Select only these columns
df = df[features_to_keep]

# Set Year as index so it doesn't get normalized as data
df.set_index('Year', inplace=True)

# Check the data structure
print("Data for India loaded successfully.")
print(df.head())

dataset = df.values
target_col_index = 0  # 'total_emission' is at column 0

# ==========================================
# STEP 2: DATA PREPROCESSING
# ==========================================
# LSTMs are sensitive to scale. We normalize data to range (0, 1)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

# Function to create Sliding Window sequences
def create_sequences(data, target_col_idx, n_past, n_future):
    X, y = [], []
    for i in range(n_past, len(data) - n_future + 1):
        # Input: All features for the past 'n_past' years
        X.append(data[i - n_past:i, :]) 
        # Output: The Target column for the 'n_future' year
        y.append(data[i + n_future - 1, target_col_idx]) 
    return np.array(X), np.array(y)

# Hyperparameters
n_past = 3   # Look back at 3 years of history to predict the next
n_future = 1 # Predict 1 year ahead

X, y = create_sequences(scaled_data, target_col_index, n_past, n_future)

# Split into Train and Test (Sequential split, NO shuffling for Time Series)
split_point = int(len(X) * 0.80) # 80% training, 20% testing
X_train, X_test = X[:split_point], X[split_point:]
y_train, y_test = y[:split_point], y[split_point:]

print(f"Training shapes: X={X_train.shape}, y={y_train.shape}")
print(f"Testing shapes:  X={X_test.shape}, y={y_test.shape}")

# ==========================================
# STEP 3: BUILD THE LSTM MODEL
# ==========================================
model = Sequential()

# Layer 1: LSTM
# units=50: Number of neurons (Internal memory)
# input_shape: (Lookback Window, Number of Features)
model.add(LSTM(units=50, return_sequences=False, input_shape=(X_train.shape[1], X_train.shape[2])))

# Layer 2: Dropout (Regularization to prevent overfitting)
model.add(Dropout(0.2))

# Layer 3: Output Layer (1 neuron for the predicted emission value)
model.add(Dense(units=1))

# Compile
model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')

# ==========================================
# STEP 4: TRAIN THE MODEL
# ==========================================
print("Starting training...")
history = model.fit(
    X_train, y_train,
    epochs=100,          # How many times to go through the data
    batch_size=4,        # Update weights every 4 samples
    validation_data=(X_test, y_test),
    verbose=1
)

# ==========================================
# STEP 5: VISUALIZATION & PREDICTION
# ==========================================

# Make predictions on the test set
predictions = model.predict(X_test)

# --- INVERSE TRANSFORM (Scaling back to original values) ---
# We created a scaler for 5 columns, so we need a dummy array of shape (N, 5) to unscale
dummy_array = np.zeros((len(predictions), dataset.shape[1]))
# Put predicted values into the target column slot (column 0)
dummy_array[:, target_col_index] = predictions.flatten()
# Inverse transform
inverse_predictions = scaler.inverse_transform(dummy_array)[:, target_col_index]

# Do the same for the Actual values (y_test)
dummy_array_y = np.zeros((len(y_test), dataset.shape[1]))
dummy_array_y[:, target_col_index] = y_test.flatten()
inverse_actuals = scaler.inverse_transform(dummy_array_y)[:, target_col_index]

# Plot 1: Actual vs Predicted
plt.figure(figsize=(12, 6))
plt.plot(inverse_actuals, label='Actual Emissions', color='blue', linewidth=2)
plt.plot(inverse_predictions, label='Predicted Emissions (LSTM)', color='red', linestyle='dashed', linewidth=2)
plt.title('Agricultural CO2 Emissions (India): Actual vs Predicted')
plt.xlabel('Time Steps (Test Data)')
plt.ylabel('Total Emissions (kt CO2 eq)')
plt.legend()
plt.grid(True)
plt.show()

# Plot 2: Training Loss (To check for overfitting)
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Training Progress')
plt.xlabel('Epochs')
plt.ylabel('Loss (Mean Squared Error)')
plt.legend()
plt.show()