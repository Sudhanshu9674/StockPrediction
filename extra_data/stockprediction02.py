import numpy as np
import pandas as pd
import yfinance as yf
from collections import deque
from sklearn.preprocessing import MinMaxScaler
from ta import add_all_ta_features
from keras.models import Sequential
from keras.layers import Dense, LSTM, Dropout, Bidirectional, GRU
import plotly.graph_objects as go
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Constants
LSTM_UNITS = 60
DROPOUT_RATE = 0.2
BATCH_SIZE = 64
EPOCHS = 50
FUTURE_DAYS = 100

# Pivotal point constants
RESISTANCE_THRESHOLD = 0.03
SUPPORT_THRESHOLD = 0.03


def fetch_stock_data(ticker, start_date, end_date):
    data = yf.download(ticker, start=start_date, end=end_date)
    data = add_all_ta_features(data, open="Open", high="High", low="Low", close="Close", volume="Volume", fillna=True)
    return data[['Close', 'Volume']]


def preprocess_data(data):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    x_train, y_train = [], []
    for i in range(LSTM_UNITS, len(scaled_data)):
        x_train.append(scaled_data[i - LSTM_UNITS:i, :])
        y_train.append(scaled_data[i, 0])

    x_train, y_train = np.array(x_train), np.array(y_train)

    return x_train, y_train, scaled_data, scaler


def build_complex_model(input_shape):
    model = Sequential()
    model.add(LSTM(units=LSTM_UNITS, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(DROPOUT_RATE))
    model.add(Bidirectional(LSTM(units=LSTM_UNITS, return_sequences=True)))
    model.add(Dropout(DROPOUT_RATE))
    model.add(LSTM(units=LSTM_UNITS, return_sequences=True))
    model.add(Dropout(DROPOUT_RATE))
    model.add(GRU(units=30))
    model.add(Dropout(DROPOUT_RATE))
    model.add(Dense(units=15, activation='relu'))
    model.add(Dense(units=1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model


def calculate_pivotal_points(data):
    pivotal_points = []

    for i in range(1, len(data)):
        current_price = data['Close'].iloc[i]
        previous_price = data['Close'].iloc[i - 1]

        price_change_percentage = (current_price - previous_price) / previous_price

        if price_change_percentage >= RESISTANCE_THRESHOLD:
            pivotal_points.append(('Resistance', current_price, data.index[i]))

        if price_change_percentage <= -SUPPORT_THRESHOLD:
            pivotal_points.append(('Support', current_price, data.index[i]))

    return pivotal_points


def make_trading_decision(pivotal_points, current_price):
    for point_type, price, date in pivotal_points:
        if point_type == 'Resistance' and current_price > price:
            return 'Sell'
        elif point_type == 'Support' and current_price < price:
            return 'Buy'

    return 'Hold'


def predict_future(model, last_data, scaler, n_days):
    future_predictions = []

    for _ in range(n_days):
        prediction = model.predict(np.array([last_data]))[0, 0]
        future_predictions.append(prediction)
        last_data = np.vstack((last_data[1:], [[prediction, 0]]))

    # Reshape predictions to (n_samples, 1)
    future_predictions = np.array(future_predictions).reshape(-1, 1)

    # Perform inverse transformation
    future_predictions = scaler.inverse_transform(future_predictions).flatten()

    return future_predictions


def main():
    ticker = 'AAPL'
    start_date = '2020-01-01'
    end_date = '2024-01-01'

    data = fetch_stock_data(ticker, start_date, end_date)
    x_train, y_train, scaled_data, scaler = preprocess_data(data)

    model = build_complex_model((x_train.shape[1], x_train.shape[2]))
    model.fit(x_train, y_train, batch_size=BATCH_SIZE, epochs=EPOCHS)

    test_data = scaled_data[-LSTM_UNITS:, :]
    x_test = np.array([test_data])

    predictions = []  # List to store numerical predictions
    decisions = []  # List to store trading decisions
    pivotal_points = calculate_pivotal_points(data)

    for _ in range(len(data) - len(x_train)):
        prediction = model.predict(x_test)[0, 0]
        decision = make_trading_decision(pivotal_points, prediction)
        predictions.append(prediction)
        decisions.append(decision)
        test_data = np.vstack((test_data[1:], [[prediction, 0]]))

    # Reshape predictions to (n_samples, 1)
    predictions = np.array(predictions).reshape(-1, 1)

    # Perform inverse transformation
    predictions = scaler.inverse_transform(predictions).flatten()

    last_date = data.index[-1]

    # Assuming you have a function predict_future that predicts future prices
    future_predictions = predict_future(model, test_data, scaler, n_days=FUTURE_DAYS)

    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=FUTURE_DAYS)
    future_df = pd.DataFrame(future_predictions, index=future_dates, columns=['Predictions'])

    # Plotting and printing code remains the same as in your original code

    for date, actual, pred, decision in zip(data.index[-len(predictions):], data['Close'][-len(predictions):],
                                            predictions, decisions):
        print(f"Date: {date}, Actual Price: ${actual:.2f}, Predicted Price: ${pred:.2f}, Decision: {decision}")

    # Print the future predictions
    for date, pred in future_df.iterrows():
        print(f"Date: {date}, Predicted Price: ${pred['Predictions']:.2f}")


if __name__ == '__main__':
    main()
