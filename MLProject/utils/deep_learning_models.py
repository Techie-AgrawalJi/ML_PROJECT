import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def prepare_lstm_data(data, features, target, lookback=60):
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X_scaled = scaler_X.fit_transform(data[features])
    y_scaled = scaler_y.fit_transform(data[[target]])
    
    X_lstm = []
    y_lstm = []
    
    for i in range(lookback, len(X_scaled)):
        X_lstm.append(X_scaled[i-lookback:i])
        y_lstm.append(y_scaled[i])
    
    X_lstm = np.array(X_lstm)
    y_lstm = np.array(y_lstm)
    
    return X_lstm, y_lstm, scaler_X, scaler_y

def create_lstm_model(input_shape):
    from tensorflow import keras
    from tensorflow.keras import layers
    
    model = keras.Sequential([
        layers.LSTM(50, return_sequences=True, input_shape=input_shape),
        layers.Dropout(0.2),
        layers.LSTM(50, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(50, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(25, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    return model

def train_lstm_model(df, test_size=0.2, lookback=20, epochs=10):
    from tensorflow import keras
    
    feature_columns = [col for col in df.columns if col not in ['Date', 'target', 'Open', 'High', 'Low', 'Close', 'Volume']]
    
    if len(feature_columns) < 5:
        feature_columns = ['Close', 'Volume', 'SMA_20', 'RSI', 'MACD']
        feature_columns = [col for col in feature_columns if col in df.columns]
    
    df_clean = df[feature_columns + ['target']].copy()
    df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
    df_clean = df_clean.fillna(df_clean.mean())
    
    split_idx = int(len(df_clean) * (1 - test_size))
    
    train_data = df_clean.iloc[:split_idx]
    test_data = df_clean.iloc[split_idx:]
    
    X_train, y_train, scaler_X, scaler_y = prepare_lstm_data(
        train_data,
        feature_columns,
        'target',
        lookback=lookback
    )
    
    X_test, y_test, _, _ = prepare_lstm_data(
        test_data,
        feature_columns,
        'target',
        lookback=lookback
    )
    
    if len(X_train) < 50 or len(X_test) < 10:
        raise ValueError(f"Not enough data for LSTM training (train: {len(X_train)}, test: {len(X_test)}). Try reducing lookback or using more data.")
    
    input_shape = (X_train.shape[1], X_train.shape[2])
    model = create_lstm_model(input_shape)
    
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early_stopping],
        verbose=0
    )
    
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    return {
        'model': model,
        'history': history,
        'X_test': X_test,
        'y_test': y_test.flatten(),
        'y_pred': y_pred,
        'y_pred_prob': y_pred_prob.flatten(),
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'lookback': lookback,
        'features': feature_columns
    }

def evaluate_lstm_model(lstm_results):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    y_test = lstm_results['y_test']
    y_pred = lstm_results['y_pred']
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0)
    }
    
    return metrics

def predict_next_price_movement(model, recent_data, scaler_X, lookback, features):
    recent_scaled = scaler_X.transform(recent_data[features].iloc[-lookback:])
    X_pred = recent_scaled.reshape(1, lookback, len(features))
    
    prediction_prob = model.predict(X_pred, verbose=0)[0][0]
    prediction = 1 if prediction_prob > 0.5 else 0
    
    return {
        'prediction': 'UP' if prediction == 1 else 'DOWN',
        'confidence': prediction_prob if prediction == 1 else 1 - prediction_prob
    }
