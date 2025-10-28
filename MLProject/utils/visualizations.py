import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix

def plot_stock_price(df):
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=('Stock Price', 'Trading Volume'),
        row_heights=[0.7, 0.3]
    )
    
    fig.add_trace(
        go.Candlestick(
            x=df['Date'],
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='Price'
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(
            x=df['Date'],
            y=df['Volume'],
            name='Volume',
            marker_color='lightblue'
        ),
        row=2, col=1
    )
    
    fig.update_layout(
        height=600,
        xaxis_rangeslider_visible=False,
        showlegend=True
    )
    
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    
    return fig

def plot_predictions(dates, actual, predicted, model_name):
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=actual,
        mode='lines',
        name='Actual',
        line=dict(color='blue')
    ))
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=predicted,
        mode='lines',
        name='Predicted',
        line=dict(color='red', dash='dash')
    ))
    
    fig.update_layout(
        title=f'{model_name} - Predictions vs Actual',
        xaxis_title='Date',
        yaxis_title='Price Movement',
        height=400
    )
    
    return fig

def plot_feature_importance(model, feature_names, model_name, top_n=15):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=[importances[i] for i in indices],
            y=[feature_names[i] for i in indices],
            orientation='h',
            marker_color='lightseagreen'
        ))
        
        fig.update_layout(
            title=f'{model_name} - Top {top_n} Feature Importance',
            xaxis_title='Importance',
            yaxis_title='Features',
            height=500,
            yaxis={'categoryorder': 'total ascending'}
        )
        
        return fig
    
    return None

def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Predicted Down', 'Predicted Up'],
        y=['Actual Down', 'Actual Up'],
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 16},
        showscale=True
    ))
    
    fig.update_layout(
        title=f'{model_name} - Confusion Matrix',
        height=350,
        xaxis_title='Predicted',
        yaxis_title='Actual'
    )
    
    return fig

def plot_backtesting(df, predictions, model_name):
    test_df = df.iloc[-len(predictions):].copy()
    test_df['prediction'] = predictions
    
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=('Stock Price with Predictions', 'Buy/Sell Signals'),
        row_heights=[0.7, 0.3]
    )
    
    fig.add_trace(
        go.Scatter(
            x=test_df['Date'],
            y=test_df['Close'],
            mode='lines',
            name='Close Price',
            line=dict(color='blue')
        ),
        row=1, col=1
    )
    
    buy_signals = test_df[test_df['prediction'] == 1]
    sell_signals = test_df[test_df['prediction'] == 0]
    
    fig.add_trace(
        go.Scatter(
            x=buy_signals['Date'],
            y=buy_signals['Close'],
            mode='markers',
            name='Buy Signal',
            marker=dict(color='green', size=10, symbol='triangle-up')
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=sell_signals['Date'],
            y=sell_signals['Close'],
            mode='markers',
            name='Sell Signal',
            marker=dict(color='red', size=10, symbol='triangle-down')
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=test_df['Date'],
            y=test_df['prediction'],
            mode='lines',
            name='Signal',
            fill='tonexty',
            line=dict(color='lightgreen')
        ),
        row=2, col=1
    )
    
    fig.update_layout(
        height=600,
        showlegend=True,
        title_text=f'{model_name} - Backtesting Results'
    )
    
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Signal (0=Sell, 1=Buy)", row=2, col=1)
    
    return fig
