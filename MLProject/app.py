import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from utils.data_loader import load_data_from_kaggle, process_uploaded_file, load_data_from_yfinance, get_available_tickers
from utils.feature_engineering import create_features, add_technical_indicators
from utils.ml_models import train_models, make_predictions, evaluate_models
from utils.visualizations import (
    plot_stock_price, 
    plot_predictions, 
    plot_feature_importance,
    plot_confusion_matrix,
    plot_backtesting
)
from utils.trading_signals import (
    generate_trading_signals,
    calculate_signal_metrics,
    get_recent_signals,
    simulate_trading_with_signals
)
from utils.deep_learning_models import train_lstm_model, evaluate_lstm_model
from utils.model_retraining import (
    save_model_performance,
    load_model_performance_history,
    get_model_performance_trends,
    compare_model_versions
)

st.set_page_config(
    page_title="Stock Price Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📈 Stock Price Prediction with ML & Sentiment Analysis")
st.markdown("*Predict stock price movements using historical data and news sentiment for algorithmic trading*")

if 'data' not in st.session_state:
    st.session_state.data = None
if 'full_data' not in st.session_state:
    st.session_state.full_data = None
if 'selected_ticker' not in st.session_state:
    st.session_state.selected_ticker = None
if 'models' not in st.session_state:
    st.session_state.models = None
if 'predictions' not in st.session_state:
    st.session_state.predictions = None
if 'features' not in st.session_state:
    st.session_state.features = None
if 'trading_signals' not in st.session_state:
    st.session_state.trading_signals = None
if 'lstm_results' not in st.session_state:
    st.session_state.lstm_results = None

with st.sidebar:
    st.header("⚙️ Configuration")
    
    data_source = st.radio(
        "Select Data Source:",
        ["Upload CSV File", "Yahoo Finance Live", "Kaggle API"]
    )
    
    if data_source == "Yahoo Finance Live":
        st.subheader("Real-Time Data Fetching")
        st.markdown("*Fetch live stock data from Yahoo Finance*")
        
        ticker_symbol = st.text_input(
            "Stock Ticker Symbol",
            value="AAPL",
            help="Enter stock ticker (e.g., AAPL, GOOGL, MSFT)"
        ).upper()
        
        col1, col2 = st.columns(2)
        with col1:
            period = st.selectbox(
                "Time Period",
                ["1mo", "3mo", "6mo", "1y", "2y", "5y", "max"],
                index=3,
                help="Historical data period"
            )
        with col2:
            interval = st.selectbox(
                "Interval",
                ["1d", "1wk", "1mo"],
                index=0,
                help="Data interval"
            )
        
        if st.button("📊 Fetch Live Data"):
            if ticker_symbol:
                with st.spinner(f"Fetching {ticker_symbol} data from Yahoo Finance..."):
                    try:
                        data = load_data_from_yfinance(ticker_symbol, period=period, interval=interval)
                        if data is not None:
                            st.session_state.data = data
                            st.session_state.full_data = data
                            st.session_state.selected_ticker = ticker_symbol
                            st.success(f"✅ Successfully loaded {len(data)} records for {ticker_symbol}!")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
            else:
                st.warning("Please enter a stock ticker symbol")
    
    elif data_source == "Kaggle API":
        st.subheader("Kaggle API Setup")
        st.markdown("*Securely provide your Kaggle credentials*")
        
        kaggle_username = st.text_input(
            "Kaggle Username",
            value=os.environ.get('KAGGLE_USERNAME', ''),
            help="Your Kaggle username"
        )
        kaggle_key = st.text_input(
            "Kaggle API Key",
            value=os.environ.get('KAGGLE_KEY', ''),
            type="password",
            help="Your Kaggle API key from kaggle.com/account"
        )
        
        dataset_name = st.text_input(
            "Dataset Name",
            value="jacksoncrow/stock-market-dataset",
            help="Format: username/dataset-name"
        )
        
        if st.button("📥 Download from Kaggle"):
            if kaggle_username and kaggle_key:
                with st.spinner("Downloading dataset from Kaggle..."):
                    try:
                        os.environ['KAGGLE_USERNAME'] = kaggle_username
                        os.environ['KAGGLE_KEY'] = kaggle_key
                        
                        data = load_data_from_kaggle(dataset_name)
                        if data is not None:
                            st.session_state.full_data = data
                            tickers, ticker_col = get_available_tickers(data)
                            if tickers:
                                st.session_state.data = data[data[ticker_col] == tickers[0]].copy()
                                st.session_state.selected_ticker = tickers[0]
                            else:
                                st.session_state.data = data
                                st.session_state.selected_ticker = None
                            st.success(f"✅ Successfully loaded {len(data)} records!")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
            else:
                st.warning("Please provide both username and API key")
    
    else:
        st.subheader("Upload Data")
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=['csv'],
            help="Upload Yahoo Finance historical stock data with columns: Date, Open, High, Low, Close, Volume"
        )
        
        if uploaded_file is not None:
            with st.spinner("Processing uploaded file..."):
                data = process_uploaded_file(uploaded_file)
                if data is not None:
                    st.session_state.full_data = data
                    tickers, ticker_col = get_available_tickers(data)
                    if tickers:
                        st.session_state.data = data[data[ticker_col] == tickers[0]].copy()
                        st.session_state.selected_ticker = tickers[0]
                    else:
                        st.session_state.data = data
                        st.session_state.selected_ticker = None
                    st.success(f"✅ Successfully loaded {len(data)} records!")
    
    st.markdown("---")
    
    if st.session_state.data is not None:
        if st.session_state.full_data is not None:
            tickers, ticker_col = get_available_tickers(st.session_state.full_data)
            if tickers and len(tickers) > 1:
                st.subheader("📌 Stock Selection")
                selected = st.selectbox(
                    "Select Ticker to Analyze",
                    tickers,
                    index=tickers.index(st.session_state.selected_ticker) if st.session_state.selected_ticker in tickers else 0
                )
                
                if selected != st.session_state.selected_ticker:
                    st.session_state.selected_ticker = selected
                    st.session_state.data = st.session_state.full_data[st.session_state.full_data[ticker_col] == selected].copy()
                    st.session_state.models = None
                    st.session_state.predictions = None
                    st.session_state.features = None
                    st.rerun()
                
                st.markdown(f"*Analyzing: **{selected}*** ({len(st.session_state.data)} records)")
                st.markdown("---")
        
        st.subheader("Model Configuration")
        
        test_size = st.slider(
            "Test Set Size (%)",
            min_value=10,
            max_value=40,
            value=20,
            step=5
        )
        
        model_types = st.multiselect(
            "Select Models",
            ["Random Forest", "Gradient Boosting", "Logistic Regression"],
            default=["Random Forest", "Gradient Boosting"]
        )
        
        use_lstm = st.checkbox(
            "🧠 Include LSTM Deep Learning Model",
            value=False,
            help="Train an LSTM neural network for time-series prediction (takes longer)"
        )
        
        col1, col2 = st.columns(2)
        with col1:
            train_button = st.button("🚀 Train Models", use_container_width=True)
        with col2:
            retrain_button = st.button("🔄 Retrain Models", use_container_width=True, 
                                       help="Retrain with same configuration and track performance history")
        
        if train_button or retrain_button:
            with st.spinner("Training models..."):
                try:
                    data_with_features = create_features(st.session_state.data)
                    
                    models, X_train, X_test, y_train, y_test, feature_names = train_models(
                        data_with_features,
                        test_size=test_size/100,
                        model_types=model_types
                    )
                    
                    st.session_state.models = models
                    st.session_state.features = {
                        'X_train': X_train,
                        'X_test': X_test,
                        'y_train': y_train,
                        'y_test': y_test,
                        'feature_names': feature_names,
                        'data_with_features': data_with_features
                    }
                    
                    predictions = make_predictions(models, X_test)
                    st.session_state.predictions = predictions
                    
                    trading_signals = generate_trading_signals(models, X_test, feature_names)
                    st.session_state.trading_signals = trading_signals
                    
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    for model_name, metrics in evaluate_models(models, X_test, y_test).items():
                        save_model_performance(model_name, metrics, timestamp)
                    
                    if use_lstm:
                        with st.spinner("Training LSTM model (this may take a minute)..."):
                            try:
                                lstm_results = train_lstm_model(data_with_features, test_size=test_size/100)
                                st.session_state.lstm_results = lstm_results
                                st.success("✅ All models trained successfully including LSTM!")
                            except Exception as e:
                                st.warning(f"LSTM training failed: {str(e)}. Traditional models trained successfully.")
                                st.session_state.lstm_results = None
                    else:
                        st.success("✅ Models trained successfully!")
                except Exception as e:
                    st.error(f"Error during training: {str(e)}")

if st.session_state.data is not None:
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📊 Data Overview", "📈 Analysis", "🤖 Model Performance", "🎯 Trading Signals", "💹 Backtesting", "🔄 Training History"])
    
    with tab1:
        st.subheader("Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Records", len(st.session_state.data))
        with col2:
            if 'Date' in st.session_state.data.columns:
                date_range = (st.session_state.data['Date'].max() - st.session_state.data['Date'].min()).days
                st.metric("Date Range (days)", f"{date_range}")
        with col3:
            if 'Close' in st.session_state.data.columns:
                st.metric("Avg Close Price", f"${st.session_state.data['Close'].mean():.2f}")
        with col4:
            if 'Volume' in st.session_state.data.columns:
                st.metric("Avg Volume", f"{st.session_state.data['Volume'].mean():,.0f}")
        
        st.markdown("### Sample Data")
        st.dataframe(st.session_state.data.head(20), use_container_width=True)
        
        if 'Close' in st.session_state.data.columns and 'Date' in st.session_state.data.columns:
            st.markdown("### Stock Price History")
            fig = plot_stock_price(st.session_state.data)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        if st.session_state.features is not None:
            st.subheader("Feature Analysis")
            
            data_with_features = st.session_state.features['data_with_features']
            
            st.markdown("### Technical Indicators")
            indicators = ['Close', 'SMA_20', 'SMA_50', 'EMA_12', 'EMA_26']
            available_indicators = [ind for ind in indicators if ind in data_with_features.columns]
            
            if available_indicators:
                fig = go.Figure()
                for ind in available_indicators:
                    fig.add_trace(go.Scatter(
                        x=data_with_features['Date'],
                        y=data_with_features[ind],
                        mode='lines',
                        name=ind
                    ))
                fig.update_layout(
                    title="Price and Moving Averages",
                    xaxis_title="Date",
                    yaxis_title="Price ($)",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                if 'RSI' in data_with_features.columns:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=data_with_features['Date'],
                        y=data_with_features['RSI'],
                        mode='lines',
                        name='RSI'
                    ))
                    fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
                    fig.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
                    fig.update_layout(title="RSI Indicator", height=300)
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                if 'MACD' in data_with_features.columns:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=data_with_features['Date'],
                        y=data_with_features['MACD'],
                        mode='lines',
                        name='MACD'
                    ))
                    if 'MACD_signal' in data_with_features.columns:
                        fig.add_trace(go.Scatter(
                            x=data_with_features['Date'],
                            y=data_with_features['MACD_signal'],
                            mode='lines',
                            name='Signal'
                        ))
                    fig.update_layout(title="MACD Indicator", height=300)
                    st.plotly_chart(fig, use_container_width=True)
            
            if 'sentiment' in data_with_features.columns:
                st.markdown("### Sentiment Analysis")
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=data_with_features['Date'],
                    y=data_with_features['sentiment'],
                    mode='lines',
                    name='Sentiment Score',
                    fill='tonexty'
                ))
                fig.update_layout(
                    title="News Sentiment Over Time",
                    xaxis_title="Date",
                    yaxis_title="Sentiment Score",
                    height=300
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Train models to see feature analysis")
    
    with tab3:
        if st.session_state.models is not None and st.session_state.predictions is not None:
            st.subheader("Model Performance Metrics")
            
            metrics_data = evaluate_models(
                st.session_state.models,
                st.session_state.features['X_test'],
                st.session_state.features['y_test']
            )
            
            cols = st.columns(len(metrics_data))
            for idx, (model_name, metrics) in enumerate(metrics_data.items()):
                with cols[idx]:
                    st.markdown(f"### {model_name}")
                    st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
                    st.metric("Precision", f"{metrics['precision']:.2%}")
                    st.metric("Recall", f"{metrics['recall']:.2%}")
                    st.metric("F1 Score", f"{metrics['f1']:.2%}")
            
            st.markdown("### Detailed Metrics")
            metrics_df = pd.DataFrame(metrics_data).T
            st.dataframe(metrics_df.style.highlight_max(axis=0, color='lightgreen'), use_container_width=True)
            
            st.markdown("### Confusion Matrices")
            cols = st.columns(len(st.session_state.models))
            for idx, (model_name, model) in enumerate(st.session_state.models.items()):
                with cols[idx]:
                    fig = plot_confusion_matrix(
                        st.session_state.features['y_test'],
                        st.session_state.predictions[model_name],
                        model_name
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### Feature Importance")
            for model_name, model in st.session_state.models.items():
                if hasattr(model, 'feature_importances_'):
                    fig = plot_feature_importance(
                        model,
                        st.session_state.features['feature_names'],
                        model_name
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            if st.session_state.lstm_results is not None:
                st.markdown("---")
                st.markdown("### 🧠 LSTM Deep Learning Model Performance")
                
                lstm_metrics = evaluate_lstm_model(st.session_state.lstm_results)
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{lstm_metrics['accuracy']:.2%}")
                with col2:
                    st.metric("Precision", f"{lstm_metrics['precision']:.2%}")
                with col3:
                    st.metric("Recall", f"{lstm_metrics['recall']:.2%}")
                with col4:
                    st.metric("F1 Score", f"{lstm_metrics['f1']:.2%}")
                
                st.markdown("### LSTM Training History")
                history = st.session_state.lstm_results['history']
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    y=history.history['accuracy'],
                    name='Training Accuracy',
                    mode='lines'
                ))
                if 'val_accuracy' in history.history:
                    fig.add_trace(go.Scatter(
                        y=history.history['val_accuracy'],
                        name='Validation Accuracy',
                        mode='lines'
                    ))
                fig.update_layout(
                    title="LSTM Model Accuracy Over Epochs",
                    xaxis_title="Epoch",
                    yaxis_title="Accuracy",
                    height=300
                )
                st.plotly_chart(fig, use_container_width=True)
                
                fig = plot_confusion_matrix(
                    st.session_state.lstm_results['y_test'],
                    st.session_state.lstm_results['y_pred'],
                    "LSTM"
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Train models to see performance metrics")
    
    with tab4:
        if st.session_state.trading_signals is not None and st.session_state.models is not None:
            st.subheader("Trading Signal Generator")
            
            st.markdown("### Current Signals")
            st.markdown("*Based on latest model predictions with confidence levels*")
            
            signal_metrics = calculate_signal_metrics(
                st.session_state.trading_signals,
                st.session_state.features['y_test']
            )
            
            cols = st.columns(len(signal_metrics))
            for idx, (model_name, metrics) in enumerate(signal_metrics.items()):
                with cols[idx]:
                    st.markdown(f"**{model_name}**")
                    st.metric("Buy Signals", metrics['buy_signals'])
                    st.metric("Sell Signals", metrics['sell_signals'])
                    st.metric("Hold Signals", metrics['hold_signals'])
                    st.metric("Signal Accuracy", f"{metrics['overall_accuracy']:.2%}")
            
            st.markdown("### Recent Trading Recommendations")
            recent_signals = get_recent_signals(
                st.session_state.trading_signals,
                st.session_state.features['data_with_features'],
                n=15
            )
            
            display_cols = ['Date', 'Close']
            for col in recent_signals.columns:
                if 'action' in col or 'confidence' in col or 'strength' in col:
                    display_cols.append(col)
            
            st.dataframe(
                recent_signals[display_cols].style.apply(
                    lambda x: ['background-color: #90EE90' if 'BUY' in str(v) else 
                               'background-color: #FFB6C6' if 'SELL' in str(v) else 
                               'background-color: #FFE4B5' if 'HOLD' in str(v) else '' 
                               for v in x], 
                    axis=0
                ),
                use_container_width=True
            )
            
            st.markdown("### Confidence Distribution")
            for model_name in st.session_state.models.keys():
                if f'{model_name}_confidence' in st.session_state.trading_signals.columns:
                    fig = go.Figure()
                    confidences = st.session_state.trading_signals[f'{model_name}_confidence']
                    fig.add_trace(go.Histogram(
                        x=confidences,
                        nbinsx=20,
                        name=model_name
                    ))
                    fig.update_layout(
                        title=f"{model_name} - Prediction Confidence Distribution",
                        xaxis_title="Confidence Level",
                        yaxis_title="Frequency",
                        height=300
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### Signal Strength Breakdown")
            for model_name in st.session_state.models.keys():
                if f'{model_name}_strength' in st.session_state.trading_signals.columns:
                    strength_counts = st.session_state.trading_signals[f'{model_name}_strength'].value_counts()
                    fig = go.Figure(data=[go.Pie(
                        labels=strength_counts.index,
                        values=strength_counts.values,
                        hole=0.3
                    )])
                    fig.update_layout(
                        title=f"{model_name} - Signal Strength Distribution",
                        height=350
                    )
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Train models to see trading signals")
    
    with tab5:
        if st.session_state.models is not None and st.session_state.trading_signals is not None:
            st.subheader("Portfolio Simulation & Risk Management")
            
            fig = plot_backtesting(
                st.session_state.features['data_with_features'],
                st.session_state.predictions[list(st.session_state.models.keys())[0]],
                "Prediction Signals"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### Risk Management Parameters")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                initial_capital = st.number_input("Initial Capital ($)", value=10000, step=1000, min_value=1000)
            with col2:
                stop_loss = st.slider("Stop Loss (%)", min_value=1, max_value=20, value=5) / 100
            with col3:
                take_profit = st.slider("Take Profit (%)", min_value=5, max_value=50, value=10) / 100
            with col4:
                position_size = st.slider("Position Size (%)", min_value=10, max_value=100, value=100) / 100
            
            if st.button("🔄 Run Simulation"):
                with st.spinner("Running portfolio simulation..."):
                    results = simulate_trading_with_signals(
                        st.session_state.features['data_with_features'],
                        st.session_state.trading_signals,
                        initial_capital=initial_capital,
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        position_size=position_size
                    )
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Initial Capital", f"${initial_capital:,.2f}")
                    with col2:
                        st.metric("Final Value", f"${results['final_value']:,.2f}")
                    with col3:
                        st.metric("Total Return", f"{results['total_return']:.2f}%", 
                                delta=f"{results['total_return']:.2f}%")
                    with col4:
                        st.metric("Total Trades", results['num_trades'])
                    
                    st.markdown("### Portfolio Value Over Time")
                    test_data = st.session_state.features['data_with_features'].iloc[-len(st.session_state.trading_signals):]
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=test_data['Date'],
                        y=results['portfolio_values'],
                        mode='lines',
                        name='Portfolio Value',
                        fill='tonexty',
                        line=dict(color='blue')
                    ))
                    fig.add_hline(y=initial_capital, line_dash="dash", line_color="gray", 
                                annotation_text="Initial Capital")
                    fig.update_layout(
                        xaxis_title="Date",
                        yaxis_title="Portfolio Value ($)",
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    if not results['trades'].empty:
                        st.markdown("### Trade History with Risk Management")
                        st.dataframe(
                            results['trades'].style.apply(
                                lambda x: ['background-color: #90EE90' if 'BUY' in str(v) else 
                                         'background-color: #FFB6C6' if 'SELL' in str(v) else 
                                         'background-color: #FFE4B5' if 'Stop Loss' in str(v) or 'Take Profit' in str(v) else ''
                                         for v in x],
                                axis=0
                            ),
                            use_container_width=True
                        )
                        
                        st.markdown("### Risk Management Statistics")
                        stop_loss_trades = len(results['trades'][results['trades']['Action'].str.contains('Stop Loss', na=False)])
                        take_profit_trades = len(results['trades'][results['trades']['Action'].str.contains('Take Profit', na=False)])
                        normal_trades = len(results['trades']) - stop_loss_trades - take_profit_trades
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Normal Exits", normal_trades)
                        with col2:
                            st.metric("Stop Loss Exits", stop_loss_trades)
                        with col3:
                            st.metric("Take Profit Exits", take_profit_trades)
        else:
            st.info("Train models to see backtesting results")
    
    with tab6:
        st.subheader("Model Training History & Performance Tracking")
        
        history = load_model_performance_history()
        
        if history:
            st.markdown("### Performance Trends Over Time")
            
            model_selector = st.selectbox(
                "Select Model to View History",
                list(history.keys())
            )
            
            if model_selector:
                trends = get_model_performance_trends(model_selector)
                
                if trends is not None and len(trends) > 0:
                    st.markdown(f"#### {model_selector} - Training History ({len(trends)} sessions)")
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=trends['timestamp'],
                        y=trends['accuracy'],
                        mode='lines+markers',
                        name='Accuracy',
                        line=dict(color='blue')
                    ))
                    fig.add_trace(go.Scatter(
                        x=trends['timestamp'],
                        y=trends['f1'],
                        mode='lines+markers',
                        name='F1 Score',
                        line=dict(color='green')
                    ))
                    fig.update_layout(
                        title=f"{model_selector} Performance Over Time",
                        xaxis_title="Training Session",
                        yaxis_title="Score",
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.markdown("### Detailed History")
                    st.dataframe(trends, use_container_width=True)
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Best Accuracy", f"{trends['accuracy'].max():.2%}")
                    with col2:
                        st.metric("Latest Accuracy", f"{trends['accuracy'].iloc[-1]:.2%}")
                    with col3:
                        improvement = trends['accuracy'].iloc[-1] - trends['accuracy'].iloc[0] if len(trends) > 1 else 0
                        st.metric("Overall Improvement", f"{improvement:.2%}", delta=f"{improvement:.2%}")
            
            st.markdown("---")
            st.markdown("### Model Comparison")
            
            comparison = compare_model_versions()
            
            if comparison:
                comparison_df = pd.DataFrame(comparison).T
                st.dataframe(comparison_df.style.highlight_max(subset=['accuracy_change', 'f1_change'], color='lightgreen')
                                                        .highlight_min(subset=['accuracy_change', 'f1_change'], color='#FFB6C6'),
                            use_container_width=True)
                
                st.markdown("### Performance Change Analysis")
                for model_name, data in comparison.items():
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(f"**{model_name}**")
                        accuracy_change = data['accuracy_change'] * 100
                        color = "🟢" if accuracy_change > 0 else "🔴" if accuracy_change < 0 else "🟡"
                        st.write(f"{color} Accuracy change: {accuracy_change:+.2f}%")
                    with col2:
                        f1_change = data['f1_change'] * 100
                        color = "🟢" if f1_change > 0 else "🔴" if f1_change < 0 else "🟡"
                        st.write(f"{color} F1 change: {f1_change:+.2f}%")
        else:
            st.info("No training history available yet. Train models to start tracking performance over time.")
            st.markdown("""
            ### About Training History
            
            This feature automatically tracks your model performance across training sessions:
            - **Performance Trends**: See how each model improves or degrades over time
            - **Version Comparison**: Compare latest vs previous model versions
            - **Retraining Recommendations**: Get notified when models need retraining
            
            Start training models to build your performance history!
            """)

else:
    st.info("👈 Please upload a dataset or connect to Kaggle API to get started")
    
    with st.expander("📖 How to use this application"):
        st.markdown("""
        ### Getting Started
        
        1. **Data Source**: Choose between:
           - **Upload CSV**: Upload your Yahoo Finance historical stock data
           - **Kaggle API**: Connect to Kaggle to download datasets directly
        
        2. **Kaggle Setup** (if using Kaggle API):
           - Go to kaggle.com → Account → Create New API Token
           - Enter your username and API key
           - Specify the dataset (e.g., `jacksoncrow/stock-market-dataset`)
        
        3. **Train Models**:
           - Configure test set size
           - Select ML models (Random Forest, Gradient Boosting, etc.)
           - Click "Train Models"
        
        4. **Analyze Results**:
           - **Data Overview**: View dataset statistics and price history
           - **Analysis**: Explore technical indicators and sentiment
           - **Model Performance**: Compare model metrics and feature importance
           - **Backtesting**: Simulate trading strategy performance
        
        ### Required CSV Format
        Your CSV file should contain these columns:
        - `Date`: Trading date
        - `Open`: Opening price
        - `High`: Highest price
        - `Low`: Lowest price
        - `Close`: Closing price
        - `Volume`: Trading volume
        - `sentiment` (optional): News sentiment score (-1 to 1)
        """)

st.markdown("---")
st.markdown("*Built for algorithmic trading analysis | ML-powered stock predictions*")
