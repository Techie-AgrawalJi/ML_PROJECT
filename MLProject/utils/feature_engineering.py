import pandas as pd
import numpy as np
from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange
from textblob import TextBlob

def create_features(df):
    df = df.copy()
    
    df = add_technical_indicators(df)
    
    df = add_price_features(df)
    
    df = add_volume_features(df)
    
    df = add_sentiment_features(df)
    
    df = add_target_variable(df)
    
    df = df.dropna()
    
    return df

def add_technical_indicators(df):
    close = df['Close']
    high = df['High']
    low = df['Low']
    volume = df['Volume']
    
    df['SMA_5'] = SMAIndicator(close=close, window=5).sma_indicator()
    df['SMA_10'] = SMAIndicator(close=close, window=10).sma_indicator()
    df['SMA_20'] = SMAIndicator(close=close, window=20).sma_indicator()
    df['SMA_50'] = SMAIndicator(close=close, window=50).sma_indicator()
    
    df['EMA_12'] = EMAIndicator(close=close, window=12).ema_indicator()
    df['EMA_26'] = EMAIndicator(close=close, window=26).ema_indicator()
    
    macd = MACD(close=close)
    df['MACD'] = macd.macd()
    df['MACD_signal'] = macd.macd_signal()
    df['MACD_diff'] = macd.macd_diff()
    
    df['RSI'] = RSIIndicator(close=close, window=14).rsi()
    
    stoch = StochasticOscillator(high=high, low=low, close=close)
    df['stoch_k'] = stoch.stoch()
    df['stoch_d'] = stoch.stoch_signal()
    
    bb = BollingerBands(close=close, window=20, window_dev=2)
    df['bb_high'] = bb.bollinger_hband()
    df['bb_low'] = bb.bollinger_lband()
    df['bb_mid'] = bb.bollinger_mavg()
    df['bb_width'] = (df['bb_high'] - df['bb_low']) / df['bb_mid']
    
    df['ATR'] = AverageTrueRange(high=high, low=low, close=close).average_true_range()
    
    return df

def add_price_features(df):
    df['price_change'] = df['Close'].pct_change()
    df['price_change_5'] = df['Close'].pct_change(periods=5)
    df['price_change_10'] = df['Close'].pct_change(periods=10)
    
    df['high_low_range'] = (df['High'] - df['Low']) / df['Close']
    df['close_open_diff'] = (df['Close'] - df['Open']) / df['Open']
    
    df['volatility_5'] = df['price_change'].rolling(window=5).std()
    df['volatility_20'] = df['price_change'].rolling(window=20).std()
    
    df['momentum_5'] = df['Close'] / df['Close'].shift(5) - 1
    df['momentum_10'] = df['Close'] / df['Close'].shift(10) - 1
    
    return df

def add_volume_features(df):
    df['volume_change'] = df['Volume'].pct_change()
    df['volume_ma_5'] = df['Volume'].rolling(window=5).mean()
    df['volume_ma_20'] = df['Volume'].rolling(window=20).mean()
    df['volume_ratio'] = df['Volume'] / df['volume_ma_20']
    
    df['price_volume'] = df['price_change'] * df['volume_change']
    
    return df

def add_sentiment_features(df):
    if 'sentiment' in df.columns:
        df['sentiment_ma_3'] = df['sentiment'].rolling(window=3).mean()
        df['sentiment_ma_7'] = df['sentiment'].rolling(window=7).mean()
        df['sentiment_change'] = df['sentiment'].diff()
        df['sentiment_volatility'] = df['sentiment'].rolling(window=5).std()
    else:
        df['sentiment'] = 0
        df['sentiment_ma_3'] = 0
        df['sentiment_ma_7'] = 0
        df['sentiment_change'] = 0
        df['sentiment_volatility'] = 0
    
    return df

def add_target_variable(df):
    df['future_return'] = df['Close'].shift(-1) / df['Close'] - 1
    
    df['target'] = (df['future_return'] > 0).astype(int)
    
    df = df.drop(columns=['future_return'])
    
    return df

def get_feature_columns(df):
    exclude_columns = ['Date', 'target', 'Open', 'High', 'Low', 'Close', 'Volume']
    feature_columns = [col for col in df.columns if col not in exclude_columns]
    return feature_columns
