import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.optimizers import Adam

# ==========================================
# STEP 1: DATA LOADING 
# ==========================================
print("Loading dataset...")
df_raw = pd.read_csv('Agrofood_co2_emission.csv') 

# FILTER FOR INDIA
df = df_raw[df_raw['Area'] == 'India'].copy()

# Sort by Year to ensure time order
df = df.sort_values(by='Year')

# DEFINE FEATURES
features_to_keep = [
    'Year', 
    'total_emission',              # Target
    'Average Temperature °C',      
    'Rice Cultivation',            
    'Manure Management',           
    'Urban population'             
]

df = df[features_to_keep]
df.set_index('Year', inplace=True)

print("Data for India loaded successfully.")
print(df.head())

dataset = df.values
target_col_index = 0

# ==========================================
# STEP 2: DATA PREPROCESSING
# ==========================================
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

def create_sequences(data, target_col_idx, n_past, n_future):
    X, y = [], []
    for i in range(n_past, len(data) - n_future + 1):
        X.append(data[i - n_past:i, :]) 
        y.append(data[i + n_future - 1, target_col_idx]) 
    return np.array(X), np.array(y)

# Hyperparameters
n_past = 3   
n_future = 1 

X, y = create_sequences(scaled_data, target_col_index, n_past, n_future)

# Split into Train and Test
split_point = int(len(X) * 0.80) 
X_train, X_test = X[:split_point], X[split_point:]
y_train, y_test = y[:split_point], y[split_point:]

print(f"Training shapes: X={X_train.shape}, y={y_train.shape}")
print(f"Testing shapes:  X={X_test.shape}, y={y_test.shape}")

# ==========================================
# STEP 3: BUILD THE HYBRID CNN-LSTM MODEL
# ==========================================
def build_hybrid_model(input_shape):
    inputs = Input(shape=input_shape)

    # --- 1. CNN BLOCK (Feature Extraction) ---
    # Conv1D scans the 3-year window to find local trends (e.g., sharp rises)
    # filters=64: The number of features to extract
    # kernel_size=2: Looks at 2 years at a time
    # padding='same': Keeps the sequence length same so LSTM has enough steps to process
    x = Conv1D(filters=64, kernel_size=2, activation='relu', padding='same')(inputs)
    
    # Optional: Second CNN layer for deeper feature extraction
    x = Conv1D(filters=32, kernel_size=2, activation='relu', padding='same')(x)

    # Note: We avoid MaxPooling1D here because our time window (n_past=3) is very short.
    # Pooling would reduce the data too much for the LSTM to be effective.

    # --- 2. LSTM BLOCK (Time Sequence Analysis) ---
    # LSTM receives the "feature maps" created by the CNN
    x = LSTM(units=50, return_sequences=False)(x)
    x = Dropout(0.2)(x)

    # --- 3. OUTPUT BLOCK ---
    outputs = Dense(1)(x)

    model = Model(inputs=inputs, outputs=outputs, name="Hybrid_CNN_LSTM")
    return model

# Initialize the model
model = build_hybrid_model((X_train.shape[1], X_train.shape[2]))

# Compile
model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
model.summary()

# ==========================================
# STEP 4: TRAIN THE MODEL
# ==========================================
print("Starting training...")
history = model.fit(
    X_train, y_train,
    epochs=100,          
    batch_size=4,        
    validation_data=(X_test, y_test),
    verbose=1
)

# ==========================================
# STEP 5: VISUALIZATION & PREDICTION
# ==========================================

predictions = model.predict(X_test)

# Inverse Transform
dummy_array = np.zeros((len(predictions), dataset.shape[1]))
dummy_array[:, target_col_index] = predictions.flatten()
inverse_predictions = scaler.inverse_transform(dummy_array)[:, target_col_index]

dummy_array_y = np.zeros((len(y_test), dataset.shape[1]))
dummy_array_y[:, target_col_index] = y_test.flatten()
inverse_actuals = scaler.inverse_transform(dummy_array_y)[:, target_col_index]

# Plot 1: Actual vs Predicted
plt.figure(figsize=(12, 6))
plt.plot(inverse_actuals, label='Actual Emissions', color='blue', linewidth=2)
plt.plot(inverse_predictions, label='Predicted (Hybrid CNN-LSTM)', color='purple', linestyle='dashed', linewidth=2)
plt.title('Agricultural CO2 Emissions (India): Hybrid CNN-LSTM Forecast')
plt.xlabel('Time Steps (Test Data)')
plt.ylabel('Total Emissions (kt CO2 eq)')
plt.legend()
plt.grid(True)
plt.show()

# Plot 2: Training Loss
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Hybrid CNN-LSTM Training Progress')
plt.xlabel('Epochs')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.show()