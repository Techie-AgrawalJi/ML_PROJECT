import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
from utils.ml_models import train_models, evaluate_models

def save_model_performance(model_name, metrics, timestamp=None):
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    history_file = 'model_performance_history.json'
    
    if os.path.exists(history_file):
        with open(history_file, 'r') as f:
            history = json.load(f)
    else:
        history = {}
    
    if model_name not in history:
        history[model_name] = []
    
    history[model_name].append({
        'timestamp': timestamp,
        'accuracy': float(metrics['accuracy']),
        'precision': float(metrics['precision']),
        'recall': float(metrics['recall']),
        'f1': float(metrics['f1'])
    })
    
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)

def load_model_performance_history():
    history_file = 'model_performance_history.json'
    
    if os.path.exists(history_file):
        with open(history_file, 'r') as f:
            history = json.load(f)
        return history
    else:
        return {}

def retrain_models(data_with_features, test_size, model_types, save_history=True):
    models, X_train, X_test, y_train, y_test, feature_names = train_models(
        data_with_features,
        test_size=test_size,
        model_types=model_types
    )
    
    metrics_data = evaluate_models(models, X_test, y_test)
    
    if save_history:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for model_name, metrics in metrics_data.items():
            save_model_performance(model_name, metrics, timestamp)
    
    return {
        'models': models,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': feature_names,
        'metrics': metrics_data,
        'timestamp': timestamp if save_history else None
    }

def get_model_performance_trends(model_name):
    history = load_model_performance_history()
    
    if model_name not in history:
        return None
    
    model_history = history[model_name]
    
    df = pd.DataFrame(model_history)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    return df

def compare_model_versions():
    history = load_model_performance_history()
    
    if not history:
        return None
    
    comparison = {}
    
    for model_name, records in history.items():
        if len(records) >= 2:
            latest = records[-1]
            previous = records[-2]
            
            comparison[model_name] = {
                'latest_accuracy': latest['accuracy'],
                'previous_accuracy': previous['accuracy'],
                'accuracy_change': latest['accuracy'] - previous['accuracy'],
                'latest_f1': latest['f1'],
                'previous_f1': previous['f1'],
                'f1_change': latest['f1'] - previous['f1'],
                'latest_timestamp': latest['timestamp'],
                'previous_timestamp': previous['timestamp']
            }
    
    return comparison

def should_retrain(model_name, performance_threshold=0.05):
    history = load_model_performance_history()
    
    if model_name not in history or len(history[model_name]) < 2:
        return False, "Not enough training history"
    
    records = history[model_name]
    latest = records[-1]
    avg_accuracy = np.mean([r['accuracy'] for r in records[:-1]])
    
    if latest['accuracy'] < avg_accuracy - performance_threshold:
        return True, f"Current accuracy ({latest['accuracy']:.2%}) is {performance_threshold:.2%} below historical average ({avg_accuracy:.2%})"
    
    return False, "Model performance is stable"

def clear_model_history():
    history_file = 'model_performance_history.json'
    if os.path.exists(history_file):
        os.remove(history_file)
        return True
    return False
