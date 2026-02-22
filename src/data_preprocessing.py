import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    return df

def create_features(df):
    df['month'] = df.index.month
    df['day'] = df.index.day
    df['weekday'] = df.index.weekday
    
    df['lag_1'] = df['Sales'].shift(1)
    df['rolling_mean_7'] = df['Sales'].rolling(7).mean()
    
    df.dropna(inplace=True)
    return df