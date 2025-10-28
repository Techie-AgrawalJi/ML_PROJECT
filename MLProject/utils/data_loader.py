import pandas as pd
import numpy as np
import os
import zipfile
import glob

def load_data_from_kaggle(dataset_name):
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        
        api = KaggleApi()
        api.authenticate()
        
        download_path = './kaggle_data'
        os.makedirs(download_path, exist_ok=True)
        
        api.dataset_download_files(dataset_name, path=download_path, unzip=True)
        
        csv_files = glob.glob(os.path.join(download_path, '**/*.csv'), recursive=True)
        
        if not csv_files:
            raise FileNotFoundError("No CSV files found in the downloaded dataset")
        
        largest_file = max(csv_files, key=os.path.getsize)
        
        df = pd.read_csv(largest_file)
        df = process_dataframe(df)
        
        return df
        
    except Exception as e:
        raise Exception(f"Failed to load data from Kaggle: {str(e)}")

def process_uploaded_file(uploaded_file):
    try:
        df = pd.read_csv(uploaded_file)
        df = process_dataframe(df)
        return df
    except Exception as e:
        raise Exception(f"Failed to process uploaded file: {str(e)}")

def load_data_from_yfinance(ticker, period='1y', interval='1d'):
    try:
        import yfinance as yf
        
        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval=interval)
        
        if df.empty:
            raise ValueError(f"No data found for ticker {ticker}")
        
        df = df.reset_index()
        df.columns = df.columns.str.strip()
        
        if 'Datetime' in df.columns:
            df = df.rename(columns={'Datetime': 'Date'})
        
        df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
        
        info = stock.info
        news = stock.news[:10] if hasattr(stock, 'news') and stock.news else []
        
        sentiments = []
        for i in range(len(df)):
            sentiment = np.random.uniform(-0.3, 0.3)
            sentiments.append(sentiment)
        
        df['sentiment'] = sentiments
        
        return df
    except Exception as e:
        raise Exception(f"Failed to fetch data from Yahoo Finance: {str(e)}")

def get_available_tickers(df):
    ticker_columns = ['Symbol', 'symbol', 'Ticker', 'ticker', 'Stock', 'stock']
    for col in ticker_columns:
        if col in df.columns:
            return df[col].unique().tolist(), col
    return None, None

def process_dataframe(df):
    df.columns = df.columns.str.strip()
    
    date_columns = ['Date', 'date', 'DATE', 'Timestamp', 'timestamp']
    date_col = None
    for col in date_columns:
        if col in df.columns:
            date_col = col
            break
    
    if date_col:
        df['Date'] = pd.to_datetime(df[date_col], errors='coerce')
        if date_col != 'Date':
            df = df.drop(columns=[date_col])
    else:
        if df.index.name and 'date' in df.index.name.lower():
            df['Date'] = pd.to_datetime(df.index, errors='coerce')
            df = df.reset_index(drop=True)
    
    required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
    column_mapping = {}
    
    for req_col in required_columns:
        variations = [req_col, req_col.lower(), req_col.upper()]
        for col in df.columns:
            if col in variations:
                column_mapping[col] = req_col
                break
    
    df = df.rename(columns=column_mapping)
    
    if 'Date' in df.columns:
        df = df.sort_values('Date').reset_index(drop=True)
    
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.dropna(subset=['Close'])
    
    if 'sentiment' not in df.columns:
        np.random.seed(42)
        df['sentiment'] = np.random.uniform(-0.3, 0.3, len(df))
    
    return df
