from flask import Flask, render_template, request
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import os

app = Flask(__name__)

# Function to preprocess data
def preprocess_data(data):
    data = data.fillna(method='ffill')
    data['Target'] = data['Close'].shift(-1)
    data['MA5'] = data['Close'].rolling(5).mean()
    data['MA10'] = data['Close'].rolling(10).mean()
    data['Return'] = data['Close'].pct_change()
    data['PrevClose'] = data['Close'].shift(1)
    data = data.dropna()
    return data

@app.route('/', methods=['GET', 'POST'])
def index():
    predicted_price_lr = None
    predicted_price_rf = None
    prev_close = None
    trend = None
    percent_change = None
    chart_path = None

    if request.method == 'POST':
        symbol = request.form['symbol'].upper()

        # Fetch stock data
        stock = yf.Ticker(symbol)
        data = stock.history(period="5y")

        # Preprocess
        data = preprocess_data(data)

        # Prepare features
        features = ['Open','High','Low','Close','Volume','MA5','MA10','Return','PrevClose']
        X = data[features]
        y = data['Target']

        # Train models
        lr_model = LinearRegression()
        lr_model.fit(X, y)

        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X, y)

        # Predict next-day price using last row
        last_row = X.iloc[-1].values.reshape(1, -1)
        predicted_price_lr = lr_model.predict(last_row)[0]
        predicted_price_rf = rf_model.predict(last_row)[0]

        # Previous close
        prev_close = data['Close'].iloc[-1]
        change = predicted_price_rf - prev_close
        percent_change = (change / prev_close) * 100

        if change > 0:
            trend = "📈 Uptrend"
        elif change < 0:
            trend = "📉 Downtrend"
        else:
            trend = "➡️ Neutral"

        # -------------------
        # Chart: Actual vs Predicted (last 100 points)
        # -------------------
        data['Predicted_RF'] = rf_model.predict(X)
        last_100 = data.tail(100)

        plt.figure(figsize=(10,5))
        plt.plot(last_100.index, last_100['Close'], label="Actual Prices", color="blue")
        plt.plot(last_100.index, last_100['Predicted_RF'], label="Predicted (RF)", color="orange", linestyle="dashed")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.title(f"{symbol} - Actual vs Predicted (Last 100 days)")
        plt.legend()

        # Save chart to static folder
        if not os.path.exists("static"):
            os.makedirs("static")
        chart_path = f"static/{symbol}_chart.png"
        plt.savefig(chart_path)
        plt.close()

    return render_template(
        'index.html',
        lr=predicted_price_lr,
        rf=predicted_price_rf,
        prev_close=prev_close,
        percent_change=percent_change,
        trend=trend,
        chart_path=chart_path
    )

if __name__ == '__main__':
    app.run(debug=True)
