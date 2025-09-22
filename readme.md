# Ethereum Price Prediction

This project applies **machine learning models** to predict the **next-hour closing price of Ethereum (ETH)** using historical OHLCV data.  
We compare a **baseline** model with more advanced approaches, such as **Linear Regression, Ridge, Lasso, Random Forest (Ranger), and XGBoost**.  

---

## Project Overview

- **Goal:** Predict Ethereum's next-hour closing price (`Close_t+1`)  
- **Dataset:** Kaggle – [Ethereum Historical Data (OHLCV)](https://www.kaggle.com/datasets/viniciusqroz/ethereum-historical-data)  
- **Frequency:** Minute-level data aggregated to hourly frequency  
- **Models Used:**
  - Baseline (last value persistence)
  - Linear Regression
  - Ridge Regression
  - Lasso Regression
  - Random Forest (Ranger implementation)
  - XGBoost (CPU/GPU if available)
- **Evaluation Metrics:** RMSE, MAE, MAPE, R²  

---

## Repository Structure

```
.
├── data/                        # Folder where dataset should be placed (not included in repo)
├── Eth_Price_Prediction.R       # Main R script
├── Eth_Price_Prediction.Rmd     # RMarkdown report
├── Eth_Price_Prediction.pdf     # Knitted PDF report
└── README.md                    # Project documentation
```

---

## Dataset

The dataset is **too large** to be included in this repository.  
Please download it directly from Kaggle:

[Ethereum Historical Data (OHLCV)](https://www.kaggle.com/datasets/viniciusqroz/ethereum-historical-data)  

### Option 1: Using Kaggle API (recommended)

1. Install Kaggle API:
   ```bash
   pip install kaggle
   ```
2. Authenticate by placing your `kaggle.json` file in:
   - **Linux/Mac:** `~/.kaggle/kaggle.json`
   - **Windows:** `C:\Users\<YourUser>\.kaggle\kaggle.json`
3. Download the dataset:
   ```bash
   kaggle datasets download -d viniciusqroz/ethereum-historical-data
   unzip ethereum-historical-data.zip -d data
   ```

### Option 2: Manual Download
Download the zip file manually from the Kaggle link and extract it into the `data/` folder.

---

## Installation

This project requires **R (≥ 4.0)** and the following packages:

```r
install.packages(c("tidyverse", "lubridate", "zoo", "glmnet",
                   "ranger", "xgboost", "caret", "knitr"))
```

---

## Running the Project

1. Open `Eth_Price_Prediction.R` in RStudio and run it step by step  
   or  
2. Knit `Eth_Price_Prediction.Rmd` to generate the PDF report  

The script will:
- Load and preprocess the dataset
- Aggregate minute-level data into hourly frequency
- Engineer lagged features, returns, volatility, and moving averages
- Train multiple machine learning models
- Evaluate results with multiple error metrics
- Generate comparison tables and prediction plots

---

## Results (Summary)

| Model                    | RMSE  | MAE  | MAPE | R²   |
|---------------------------|-------|-----|------|------|
| Baseline (Close_today)   | 22.2  | 14.4 | 0.48 | 0.999|
| Linear Regression        | 22.2  | 14.4 | 0.48 | 0.999|
| Ridge                    | 61.6  | 49.9 | 1.61 | 0.993|
| Lasso                    | 56.2  | 49.2 | 1.57 | 0.994|
| Ranger RF                | 24.2  | 16.2 | 0.54 | 0.999|
| XGBoost                  | 26.3  | 17.9 | 0.59 | 0.999|

---

## Discussion

While the models achieve **very high R² scores**, this is misleading:  

- ETH prices are **highly autocorrelated**, meaning the last value is already a strong predictor of the next.  
- Models learn to approximate persistence, not true forecasting ability.  
- Cryptocurrency prices are influenced by **unpredictable external events** (regulation, hacks, global news), which are not captured by OHLCV data.  
- Therefore, while machine learning models can fit past data well, **reliable forecasting of Ethereum prices remains unrealistic** using only historical OHLC data.  

---

## Future Work

- Incorporate **on-chain metrics** (transactions, gas fees, staking data).  
- Add **sentiment analysis** from news and social media.  
- Explore **deep learning architectures** (LSTM, Transformers) for sequential data.  

---

## References

- Kaggle Dataset: [Ethereum Historical Data (OHLCV)](https://www.kaggle.com/datasets/viniciusqroz/ethereum-historical-data)  
---

