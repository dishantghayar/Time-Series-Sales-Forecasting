import pickle
from statsmodels.tsa.arima.model import ARIMA
from data_preprocessing import load_data

df = load_data('data/sales.csv')

model = ARIMA(df['Sales'], order=(1,1,1))
model_fit = model.fit()

pickle.dump(model_fit, open('models/model.pkl', 'wb'))

print("ARIMA Model Saved Successfully!")