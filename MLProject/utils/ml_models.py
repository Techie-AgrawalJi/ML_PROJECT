import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from utils.feature_engineering import get_feature_columns

def train_models(df, test_size=0.2, model_types=['Random Forest', 'Gradient Boosting']):
    feature_columns = get_feature_columns(df)
    
    X = df[feature_columns].copy()
    y = df['target'].copy()
    
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.mean())
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {}
    
    if 'Random Forest' in model_types:
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_train_scaled, y_train)
        models['Random Forest'] = rf_model
    
    if 'Gradient Boosting' in model_types:
        gb_model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        gb_model.fit(X_train_scaled, y_train)
        models['Gradient Boosting'] = gb_model
    
    if 'Logistic Regression' in model_types:
        lr_model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            solver='lbfgs'
        )
        lr_model.fit(X_train_scaled, y_train)
        models['Logistic Regression'] = lr_model
    
    return models, X_train_scaled, X_test_scaled, y_train, y_test, feature_columns

def make_predictions(models, X_test):
    predictions = {}
    
    for model_name, model in models.items():
        y_pred = model.predict(X_test)
        predictions[model_name] = y_pred
    
    return predictions

def evaluate_models(models, X_test, y_test):
    metrics = {}
    
    for model_name, model in models.items():
        y_pred = model.predict(X_test)
        
        metrics[model_name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0)
        }
    
    return metrics

def get_feature_importance(model, feature_names, top_n=15):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        return {
            'features': [feature_names[i] for i in indices],
            'importance': [importances[i] for i in indices]
        }
    else:
        return None
