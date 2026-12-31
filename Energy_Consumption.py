
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


metadata_url = "https://raw.githubusercontent.com/buds-lab/the-building-data-genome-project/master/data/raw/meta_open.csv"

energy_url = "https://raw.githubusercontent.com/buds-lab/the-building-data-genome-project/master/data/raw/temp_open_utc.csv"


metadata = pd.read_csv(metadata_url)

energy_data = pd.read_csv(energy_url)

# Display basic information
print("DATASET IMPORT SUCCESSFUL")
print("--------------------------------")

print("Building metadata shape:", metadata.shape)
print("Energy data shape:", energy_data.shape)

print("\nBUILDING METADATA")
print(metadata.head())

print("\nENERGY CONSUMPTION DATA")
print(energy_data.head())


# In[2]:


# Inspect dataset structure

print("ENERGY DATA INFORMATION")
print("-----------------------")
energy_data.info()

print("\nENERGY DATA COLUMNS")
print(energy_data.columns.tolist())

print("\nMETADATA COLUMNS")
print(metadata.columns.tolist())

print("\nMISSING VALUES")
print(energy_data.isnull().sum().sum())

print("\nDATE RANGE")
print("Start:", energy_data.columns[1])
print("End:", energy_data.columns[-1])


# In[3]:


# Convert timestamps to datetime
energy_data["timestamp"] = pd.to_datetime(
    energy_data["timestamp"],
    errors="coerce"
)

# Actual date range
print("DATASET DATE RANGE")
print("------------------")
print("Start:", energy_data["timestamp"].min())
print("End:", energy_data["timestamp"].max())
print("Total timestamps:", len(energy_data))

# Calculate missing percentage for each building
building_columns = energy_data.columns.drop("timestamp")

building_completeness = pd.DataFrame({
    "Building": building_columns,
    "Available Readings": energy_data[building_columns].count().values,
    "Missing Readings": energy_data[building_columns].isnull().sum().values,
    "Completeness (%)": (
        energy_data[building_columns].count().values
        / len(energy_data) * 100
    )
})

# Match building IDs with metadata
building_completeness = building_completeness.merge(
    metadata,
    left_on="Building",
    right_on="uid",
    how="left"
)

# Show the 15 buildings with the highest completeness
building_completeness = building_completeness.sort_values(
    "Completeness (%)",
    ascending=False
)

print("\nTOP 15 BUILDINGS BY DATA COMPLETENESS")
print(
    building_completeness[
        [
            "Building",
            "Completeness (%)",
            "primaryspaceusage",
            "industry",
            "sqft"
        ]
    ].head(15).round(2)
)


# In[4]:


# Examine observation periods for the top buildings

top_buildings = building_completeness.head(5)["Building"].tolist()

for building in top_buildings:

    readings = energy_data[["timestamp", building]].dropna()

    print(f"\nBUILDING: {building}")
    print("Available readings:", len(readings))
    print("First reading:", readings["timestamp"].min())
    print("Last reading:", readings["timestamp"].max())
    print("Unique dates:", readings["timestamp"].nunique())

# Inspect metadata date ranges
print("\nBUILDING METADATA DATE RANGES")
print(
    building_completeness[
        ["Building", "datastart", "dataend", "primaryspaceusage"]
    ].head(10)
)


# In[5]:


# Extract Office_Bobbi energy consumption

building = "Office_Bobbi"

energy = energy_data[["timestamp", building]].copy()

energy = energy.dropna()

energy = energy.rename(
    columns={building: "Energy_Consumption"}
)

energy = energy.sort_values("timestamp")
energy = energy.set_index("timestamp")

print("BUILDING:", building)
print("Dataset shape:", energy.shape)
print("Start:", energy.index.min())
print("End:", energy.index.max())
print("Missing values:", energy.isnull().sum().sum())
print("Duplicate timestamps:", energy.index.duplicated().sum())
print("Average consumption:", energy["Energy_Consumption"].mean())
print("Minimum consumption:", energy["Energy_Consumption"].min())
print("Maximum consumption:", energy["Energy_Consumption"].max())

print(energy.head())
print(energy.describe())


# In[6]:


# Visualize energy consumption patterns

plt.figure(figsize=(15, 5))

plt.plot(
    energy.index,
    energy["Energy_Consumption"],
    linewidth=0.6
)

plt.title("Hourly Energy Consumption - Office_Bobbi (2012)")
plt.xlabel("Date")
plt.ylabel("Energy Consumption")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/consumption.png", dpi=150, bbox_inches="tight")
plt.show()


# In[7]:


# Extract time-based information
energy["Hour"] = energy.index.hour
energy["DayOfWeek"] = energy.index.dayofweek
energy["Month"] = energy.index.month

# Average consumption by hour
hourly_pattern = energy.groupby("Hour")["Energy_Consumption"].mean()

# Average consumption by day of week
weekly_pattern = energy.groupby("DayOfWeek")["Energy_Consumption"].mean()

# Plot both patterns
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

hourly_pattern.plot(
    ax=axes[0],
    marker="o"
)
axes[0].set_title("Average Energy Consumption by Hour")
axes[0].set_xlabel("Hour of Day")
axes[0].set_ylabel("Energy Consumption")
axes[0].grid(alpha=0.3)

weekly_pattern.plot(
    ax=axes[1],
    marker="o"
)
axes[1].set_title("Average Energy Consumption by Day")
axes[1].set_xlabel("Day (0=Monday, 6=Sunday)")
axes[1].set_ylabel("Energy Consumption")
axes[1].set_xticks(range(7))
axes[1].set_xticklabels(
    ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("results/patterns.png", dpi=150, bbox_inches="tight")
plt.show()

print("AVERAGE CONSUMPTION BY HOUR")
print(hourly_pattern.round(2))

print("\nAVERAGE CONSUMPTION BY DAY")
print(weekly_pattern.round(2))


# In[8]:


# Create a separate modelling dataset
model_data = energy[["Energy_Consumption"]].copy()

# Historical consumption features
model_data["Lag_1"] = model_data["Energy_Consumption"].shift(1)
model_data["Lag_24"] = model_data["Energy_Consumption"].shift(24)
model_data["Lag_168"] = model_data["Energy_Consumption"].shift(168)

# Rolling averages (shift first to prevent data leakage)
model_data["Rolling_Mean_24"] = (
    model_data["Energy_Consumption"].shift(1).rolling(24).mean()
)

model_data["Rolling_Mean_168"] = (
    model_data["Energy_Consumption"].shift(1).rolling(168).mean()
)

# Time-based features
model_data["Hour"] = model_data.index.hour
model_data["DayOfWeek"] = model_data.index.dayofweek
model_data["Month"] = model_data.index.month

# Target: next hour's consumption
model_data["Target"] = model_data["Energy_Consumption"].shift(-1)

# Remove rows containing missing values
model_data = model_data.dropna()

print("FEATURE ENGINEERING COMPLETED")
print("Model dataset shape:", model_data.shape)
print("\nFeatures:")
print(model_data.columns.tolist())

print(model_data.head())


# In[9]:


from sklearn.model_selection import train_test_split

# Separate input features and target
X = model_data.drop(columns=["Target"])
y = model_data["Target"]

# Chronological 80:20 split
split_index = int(len(model_data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("TRAINING AND TESTING SPLIT")
print("--------------------------")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

print("\nTRAINING PERIOD")
print("Start:", X_train.index.min())
print("End:", X_train.index.max())

print("\nTESTING PERIOD")
print("Start:", X_test.index.min())
print("End:", X_test.index.max())


# In[10]:


from sklearn.preprocessing import MinMaxScaler

# Scale input features
feature_scaler = MinMaxScaler()

X_train_scaled = feature_scaler.fit_transform(X_train)
X_test_scaled = feature_scaler.transform(X_test)

# Scale target separately
target_scaler = MinMaxScaler()

y_train_scaled = target_scaler.fit_transform(
    y_train.to_numpy().reshape(-1, 1)
)

y_test_scaled = target_scaler.transform(
    y_test.to_numpy().reshape(-1, 1)
)

print("SCALING COMPLETED")
print("-----------------")
print("Scaled X_train:", X_train_scaled.shape)
print("Scaled X_test:", X_test_scaled.shape)
print("Scaled y_train:", y_train_scaled.shape)
print("Scaled y_test:", y_test_scaled.shape)


# In[11]:


# Prepare sequences for LSTM and GRU

sequence_length = 24

def create_sequences(X, y, sequence_length):
    X_seq = []
    y_seq = []

    for i in range(sequence_length, len(X)):
        X_seq.append(X[i-sequence_length+1:i+1])
        y_seq.append(y[i])

    return np.array(X_seq), np.array(y_seq)


X_train_seq, y_train_seq = create_sequences(
    X_train_scaled,
    y_train_scaled,
    sequence_length
)

# Include the final 24 training observations as context
X_test_combined = np.concatenate(
    [X_train_scaled[-sequence_length:], X_test_scaled],
    axis=0
)

y_test_combined = np.concatenate(
    [y_train_scaled[-sequence_length:], y_test_scaled],
    axis=0
)

X_test_seq, y_test_seq = create_sequences(
    X_test_combined,
    y_test_combined,
    sequence_length
)

print("SEQUENCE PREPARATION COMPLETED")
print("--------------------------------")
print("Training sequences:", X_train_seq.shape)
print("Training targets:", y_train_seq.shape)
print("Testing sequences:", X_test_seq.shape)
print("Testing targets:", y_test_seq.shape)


# In[12]:


from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Train Random Forest
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# Generate predictions
rf_predictions = rf_model.predict(X_test)

# Evaluate
rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_predictions))
rf_r2 = r2_score(y_test, rf_predictions)

print("RANDOM FOREST RESULTS")
print("---------------------")
print("MAE:", round(rf_mae, 4))
print("RMSE:", round(rf_rmse, 4))
print("R² Score:", round(rf_r2, 4))


# In[13]:


from xgboost import XGBRegressor

# Train XGBoost
xgb_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(X_train, y_train)

# Generate predictions
xgb_predictions = xgb_model.predict(X_test)

# Evaluate
xgb_mae = mean_absolute_error(y_test, xgb_predictions)
xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_predictions))
xgb_r2 = r2_score(y_test, xgb_predictions)

print("XGBOOST RESULTS")
print("---------------")
print("MAE:", round(xgb_mae, 4))
print("RMSE:", round(xgb_rmse, 4))
print("R² Score:", round(xgb_r2, 4))


# In[14]:


from lightgbm import LGBMRegressor

# Train LightGBM
lgbm_model = LGBMRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=-1,
    num_leaves=31,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

lgbm_model.fit(X_train, y_train)

# Generate predictions
lgbm_predictions = lgbm_model.predict(X_test)

# Evaluate
lgbm_mae = mean_absolute_error(y_test, lgbm_predictions)
lgbm_rmse = np.sqrt(mean_squared_error(y_test, lgbm_predictions))
lgbm_r2 = r2_score(y_test, lgbm_predictions)

print("LIGHTGBM RESULTS")
print("----------------")
print("MAE:", round(lgbm_mae, 4))
print("RMSE:", round(lgbm_rmse, 4))
print("R² Score:", round(lgbm_r2, 4))


# In[15]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Build LSTM model
lstm_model = Sequential([
    LSTM(64, activation="tanh", input_shape=(sequence_length, 9)),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1)
])

lstm_model.compile(
    optimizer="adam",
    loss="mse"
)

# Early stopping
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

# Train
lstm_history = lstm_model.fit(
    X_train_seq,
    y_train_seq,
    epochs=100,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop],
    shuffle=False,
    verbose=1
)

# Predict
lstm_predictions_scaled = lstm_model.predict(X_test_seq)

# Convert predictions back to original scale
lstm_predictions = target_scaler.inverse_transform(
    lstm_predictions_scaled
).flatten()

# Evaluate
lstm_mae = mean_absolute_error(y_test, lstm_predictions)
lstm_rmse = np.sqrt(mean_squared_error(y_test, lstm_predictions))
lstm_r2 = r2_score(y_test, lstm_predictions)

print("\nLSTM RESULTS")
print("------------")
print("MAE:", round(lstm_mae, 4))
print("RMSE:", round(lstm_rmse, 4))
print("R² Score:", round(lstm_r2, 4))


# In[16]:


from tensorflow.keras.layers import GRU

# Build GRU model
gru_model = Sequential([
    GRU(64, activation="tanh", input_shape=(sequence_length, 9)),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1)
])

gru_model.compile(
    optimizer="adam",
    loss="mse"
)

# Train
gru_history = gru_model.fit(
    X_train_seq,
    y_train_seq,
    epochs=100,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop],
    shuffle=False,
    verbose=1
)

# Predict
gru_predictions_scaled = gru_model.predict(X_test_seq)

# Convert predictions to original scale
gru_predictions = target_scaler.inverse_transform(
    gru_predictions_scaled
).flatten()

# Evaluate
gru_mae = mean_absolute_error(y_test, gru_predictions)
gru_rmse = np.sqrt(mean_squared_error(y_test, gru_predictions))
gru_r2 = r2_score(y_test, gru_predictions)

print("\nGRU RESULTS")
print("-----------")
print("MAE:", round(gru_mae, 4))
print("RMSE:", round(gru_rmse, 4))
print("R² Score:", round(gru_r2, 4))


# In[17]:


# Compile model evaluation results

energy_results = pd.DataFrame({
    "Model": [
        "Random Forest",
        "XGBoost",
        "LightGBM",
        "LSTM",
        "GRU"
    ],
    "MAE": [
        rf_mae,
        xgb_mae,
        lgbm_mae,
        lstm_mae,
        gru_mae
    ],
    "RMSE": [
        rf_rmse,
        xgb_rmse,
        lgbm_rmse,
        lstm_rmse,
        gru_rmse
    ],
    "R2 Score": [
        rf_r2,
        xgb_r2,
        lgbm_r2,
        lstm_r2,
        gru_r2
    ]
})

energy_results = energy_results.sort_values(
    "RMSE",
    ascending=True
).reset_index(drop=True)

print("ENERGY CONSUMPTION MODEL COMPARISON")
print(energy_results.round(4))


# In[18]:


# Store predictions for comparison
predictions = {
    "Random Forest": rf_predictions,
    "XGBoost": xgb_predictions,
    "LightGBM": lgbm_predictions,
    "LSTM": lstm_predictions,
    "GRU": gru_predictions
}

# Plot a representative 7-day section
plot_hours = 168

plt.figure(figsize=(16, 6))

plt.plot(
    y_test.index[:plot_hours],
    y_test.values[:plot_hours],
    label="Actual",
    linewidth=2
)

for name, prediction in predictions.items():
    plt.plot(
        y_test.index[:plot_hours],
        prediction[:plot_hours],
        label=name,
        alpha=0.8
    )

plt.title("Actual vs Predicted Energy Consumption (First 7 Test Days)")
plt.xlabel("Date")
plt.ylabel("Energy Consumption")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/predictions.png", dpi=150, bbox_inches="tight")
plt.show()







energy_results.to_csv("results/metrics.csv", index=False)
