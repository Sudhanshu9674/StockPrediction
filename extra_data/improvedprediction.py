import numpy as np
import pandas as pd
import yfinance as yf
from collections import deque
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import Dense, LSTM, Dropout, Bidirectional, GRU
import plotly.graph_objects as go

# Constants
LSTM_UNITS = 60
DROPOUT_RATE = 0.2


def fetch_stock_data(ticker, start_date, end_date):
    """Fetch the stock data for a given ticker and date range."""
    data = yf.download(ticker, start=start_date, end=end_date)
    return data[['Close', 'Volume']]


def preprocess_data(data):
    """Normalize the data and split into train and test sets."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    train_data_len = int(np.ceil(len(scaled_data) * .95))
    train_data = scaled_data[0:train_data_len, :]

    x_train, y_train = [], []
    for i in range(60, len(train_data)):
        x_train.append(train_data[i - 60:i, :])
        y_train.append(train_data[i, 0])

    return np.array(x_train), np.array(y_train), scaled_data, scaler, train_data_len


def build_complex_model(input_shape):
    """Build and return a complex LSTM model."""
    model = Sequential()
    model.add(LSTM(LSTM_UNITS, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(DROPOUT_RATE))
    model.add(Bidirectional(LSTM(LSTM_UNITS, return_sequences=True)))
    model.add(Dropout(DROPOUT_RATE))
    model.add(LSTM(LSTM_UNITS, return_sequences=True))
    model.add(Dropout(DROPOUT_RATE))
    model.add(GRU(units=30))
    model.add(Dropout(DROPOUT_RATE))
    model.add(Dense(units=15, activation='relu'))
    model.add(Dense(units=1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model


def predict_future(data, model, scaler, n_days=1000):
    """Predict future stock prices."""
    future_predictions = []
    last_60_days = deque(data[-60:], maxlen=60)

    for _ in range(n_days):
        next_day_input = np.array(last_60_days).reshape((1, 60, 2))
        next_day_pred = model.predict(next_day_input)
        new_day = np.array([[next_day_pred[0][0], 0]])
        last_60_days.append(new_day[0])
        future_predictions.append(new_day[0])

    future_predictions = np.array(future_predictions)
    return scaler.inverse_transform(future_predictions)[:, 0]


# Main function
def main():
    ticker = 'AAPL'
    start_date = '2020-01-01'
    end_date = '2024-01-01'

    data = fetch_stock_data(ticker, start_date, end_date)
    x_train, y_train, scaled_data, scaler, train_data_len = preprocess_data(data)

    model = build_complex_model((x_train.shape[1], x_train.shape[2]))
    model.fit(x_train, y_train, batch_size=1, epochs=1)

    test_data = scaled_data[train_data_len - 60:, :]

    x_test = []
    y_test = data.iloc[train_data_len:, :]
    for i in range(60, len(test_data)):
        x_test.append(test_data[i - 60:i, :])

    x_test = np.array(x_test)

    predictions = model.predict(x_test)
    predictions = scaler.inverse_transform(np.hstack((predictions, np.zeros((predictions.shape[0], 1)))))[:, 0]

    train = data[:train_data_len]
    valid = data[train_data_len:]
    valid.loc[:, 'Predictions'] = predictions

    # Calculate the number of days to predict to reach 2025-01-01
    last_date_in_data = data.index[-1]
    n_days_to_predict = (pd.Timestamp('2025-01-01') - last_date_in_data).days

    future_predictions = predict_future(scaled_data, model, scaler, n_days=n_days_to_predict)

    # Create a future dates range
    future_dates = pd.date_range(start=last_date_in_data + pd.Timedelta(days=1), periods=n_days_to_predict)

    future_df = pd.DataFrame(future_predictions, index=future_dates, columns=['Predictions'])

    fig = go.Figure()

    # Train data plot
    fig.add_trace(go.Scatter(x=train.index, y=train['Close'],
                             mode='lines',
                             name='Train'))

    # Actual prices plot
    fig.add_trace(go.Scatter(x=valid.index, y=valid['Close'],
                             mode='lines+markers',
                             name='Actual'))

    # Predicted prices plot
    fig.add_trace(go.Scatter(x=valid.index, y=valid['Predictions'],
                             mode='lines+markers',
                             name='Predicted'))

    # Future predicted prices plot
    fig.add_trace(go.Scatter(x=future_df.index, y=future_df['Predictions'],
                             mode='lines+markers',
                             name='Future Predictions'))

    # Layout settings
    fig.update_layout(title=f'{ticker} Stock Price Prediction',
                      xaxis_title='Date',
                      yaxis_title='Close Price USD ($)')
    fig.show()

    for date, actual, pred in zip(valid.index, valid['Close'], valid['Predictions']):
        print(f"Date: {date}, Actual Price: ${actual:.2f}, Predicted Price: ${pred:.2f}")

    # Print the future predictions till 2025-01-01
    for date, pred in future_df.iterrows():
        print(f"Date: {date}, Predicted Price: ${pred['Predictions']:.2f}")


if __name__ == '__main__':
    main()
