# 📈 Stock Price Prediction using Machine Learning

This project predicts stock prices using historical data and Machine Learning.
It fetches data from **Yahoo Finance** (via `yfinance`), preprocesses it, trains a **Linear Regression model**, and visualizes the predictions.

---

## 🚀 Features
- Fetches real-time stock market data from Yahoo Finance.
- Preprocesses historical stock data (last 5 years).
- Splits data into training and testing sets.
- Uses **Linear Regression** for prediction.
- Compares **Actual vs Predicted stock prices** with graphs.
- Displays **performance metrics (MSE, R² score)**.

---

## ⚙️ Installation

### 1. Clone or Download this Repository
You can directly download as ZIP from GitHub.

### 2. Install Dependencies
Run the following command in terminal/command prompt:

```bash
pip install -r requirements.txt
```

Contents of **requirements.txt**:
```
yfinance
pandas
numpy
matplotlib
scikit-learn
```

---

## ▶️ Usage
1. Open **VS Code** (or any IDE).
2. Run the script:

```bash
python stock_prediction.py
```

3. Enter the **Stock Ticker Symbol** when prompted.
   - Example:
     - `AAPL` → Apple
     - `MSFT` → Microsoft
     - `TSLA` → Tesla

4. The program will:
   - Fetch the last 5 years of stock data.
   - Train the ML model.
   - Predict prices on test data.
   - Show a graph comparing **Actual vs Predicted** prices.
   - Print performance metrics.

---

## 📊 Example Output

### Graph
A line graph showing how well the model predicts stock prices compared to actual values.

### Metrics
```
Mean Squared Error: 0.0123
R² Score: 0.91
```

---

## 🛠️ Future Improvements
- Use advanced ML/DL models (Random Forest, LSTMs, etc.).
- Add technical indicators (Moving Average, RSI, MACD).
- Deploy the model using **Streamlit / Flask** for a web interface.

---

## 📜 License
This project is open-source under the **MIT License**.
