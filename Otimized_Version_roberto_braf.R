##########################################################
# Ethereum Price Prediction - Final Script (with ranger RF)
# Author: Roberto
#
# This script uses Kaggle API to download Ethereum data,
# aggregates it from 1-minute to 1-hour,
# engineers features, and trains multiple ML models.
#
# NOTE: Kaggle API must be configured before running this script.
##########################################################

# --- 1. Load Required Libraries ---
packages <- c("tidyverse", "caret", "glmnet", "xgboost", "lubridate", "stringr", "zoo", "ranger")
installed <- packages %in% rownames(installed.packages())
if(any(!installed)) install.packages(packages[!installed])
lapply(packages, library, character.only = TRUE)

# --- 2. Download Dataset from Kaggle ---
if(!file.exists("ethereum-historical-data.zip")){
  cat("\nDataset zip not found. Attempting to download from Kaggle...\n")
  kaggle_cmd <- system("kaggle datasets download -d viniciusqroz/ethereum-historical-data", intern = TRUE, ignore.stderr = TRUE)
  
  if(length(kaggle_cmd) == 0){
    stop("\nERROR: Could not download dataset. 
          Please make sure Kaggle API is installed and your kaggle.json is configured.\n")
  }
}

# --- 3. Extract Dataset ---
if(!dir.exists("data")) dir.create("data")

zip_content <- unzip("ethereum-historical-data.zip", list = TRUE)

# Force selection of ethusd_1min_ohlc.csv
csv_file <- zip_content$Name[str_detect(zip_content$Name, "ethusd_1min_ohlc.csv")][1]
if(is.na(csv_file)) stop("ERROR: Could not find ethusd_1min_ohlc.csv inside the zip.")

unzip("ethereum-historical-data.zip", files = csv_file, exdir = "data")

eth <- read_csv(file.path("data", csv_file))

# --- 4. Standardize Column Names ---
colnames(eth) <- str_replace_all(colnames(eth), " ", "_")
colnames(eth) <- tolower(colnames(eth))
print(head(eth))  # debug

# --- 5. Handle Date Column ---
if("timestamp" %in% colnames(eth)){
  eth <- eth %>%
    mutate(date = as_datetime(timestamp)) %>%
    arrange(date)
} else {
  stop("ERROR: No valid timestamp column found in dataset.")
}

cat("\nDataset loaded successfully with", nrow(eth), "rows at minute-level.\n")

# --- 6. Aggregate to Hourly Data ---
eth_hourly <- eth %>%
  mutate(hour = floor_date(date, unit = "hour")) %>%
  group_by(hour) %>%
  summarise(
    open = first(open),
    high = max(high),
    low = min(low),
    close = last(close),
    volume = sum(volume),
    .groups = "drop"
  )

cat("\nDataset aggregated to hourly frequency with", nrow(eth_hourly), "rows.\n")

# --- 7. Feature Engineering ---
eth_hourly <- eth_hourly %>%
  mutate(
    close_today = close,
    close_lag1 = lag(close, 1),
    close_lag2 = lag(close, 2),
    return = (close - close_lag1) / close_lag1,
    volatility = high - low,
    sma24 = rollmean(close, k = 24, fill = NA, align = "right"),
    sma72 = rollmean(close, k = 72, fill = NA, align = "right"),
    target = lead(close, 1)
  ) %>% drop_na()

# --- 8. Train/Test Split ---
n <- nrow(eth_hourly)
train_index <- 1:floor(0.8 * n)
train <- eth_hourly[train_index, ]
test <- eth_hourly[-train_index, ]

x_train <- as.matrix(train %>% select(close_today, close_lag1, close_lag2, return, volatility, sma24, sma72))
y_train <- train$target
x_test <- as.matrix(test %>% select(close_today, close_lag1, close_lag2, return, volatility, sma24, sma72))
y_test <- test$target

# --- 9. Metrics ---
rmse <- function(actual, pred) sqrt(mean((actual - pred)^2))
mae  <- function(actual, pred) mean(abs(actual - pred))
mape <- function(actual, pred) mean(abs((actual - pred)/actual)) * 100
r2   <- function(actual, pred) 1 - sum((actual-pred)^2) / sum((actual-mean(actual))^2)

# --- 10. Models ---
## Baseline
pred_baseline <- test$close_today

## Linear Regression
lm_model <- lm(target ~ ., data = train %>% select(target, close_today, close_lag1, close_lag2, return, volatility, sma24, sma72))
pred_lm <- predict(lm_model, newdata = test)

## Ridge & Lasso
set.seed(123)
cv_ridge <- cv.glmnet(x_train, y_train, alpha = 0)
cv_lasso <- cv.glmnet(x_train, y_train, alpha = 1)
pred_ridge <- predict(cv_ridge, s = cv_ridge$lambda.min, newx = x_test)
pred_lasso <- predict(cv_lasso, s = cv_lasso$lambda.min, newx = x_test)

## Random Forest (classic) - slow
# system.time({
#   library(randomForest)
#   rf_model <- randomForest(x = x_train, y = y_train, ntree = 200, mtry = 3)
#   pred_rf <- predict(rf_model, newdata = x_test)
# })

## Random Forest (fast with ranger)
system.time({
  rf_model <- ranger(
    target ~ .,
    data = train %>% select(target, close_today, close_lag1, close_lag2, return, volatility, sma24, sma72),
    num.trees = 200,
    mtry = 3,
    seed = 123
  )
  pred_rf <- predict(rf_model, data = test)$predictions
})

## XGBoost with GPU (fallback to CPU if GPU not available)
params <- list(
  objective = "reg:squarederror",
  tree_method = "gpu_hist",
  predictor = "gpu_predictor"
)

dtrain <- xgb.DMatrix(data = x_train, label = y_train)
dtest  <- xgb.DMatrix(data = x_test, label = y_test)

cat("\nTraining XGBoost... (GPU if available)\n")
xgb_model <- tryCatch({
  xgboost(data = dtrain, nrounds = 300, params = params, verbose = 0)
}, error = function(e){
  cat("GPU not available, falling back to CPU...\n")
  xgboost(data = dtrain, nrounds = 300, objective = "reg:squarederror", verbose = 0)
})
pred_xgb <- predict(xgb_model, dtest)

# --- 11. Results Table ---
results <- tibble(
  Model = c("Baseline (Close_today)", "Linear Regression", "Ridge", "Lasso", "Ranger RF", "XGBoost"),
  RMSE = c(rmse(y_test, pred_baseline), rmse(y_test, pred_lm), rmse(y_test, pred_ridge), rmse(y_test, pred_lasso), rmse(y_test, pred_rf), rmse(y_test, pred_xgb)),
  MAE  = c(mae(y_test, pred_baseline), mae(y_test, pred_lm), mae(y_test, pred_ridge), mae(y_test, pred_lasso), mae(y_test, pred_rf), mae(y_test, pred_xgb)),
  MAPE = c(mape(y_test, pred_baseline), mape(y_test, pred_lm), mape(y_test, pred_ridge), mape(y_test, pred_lasso), mape(y_test, pred_rf), mape(y_test, pred_xgb)),
  R2   = c(r2(y_test, pred_baseline), r2(y_test, pred_lm), r2(y_test, pred_ridge), r2(y_test, pred_lasso), r2(y_test, pred_rf), r2(y_test, pred_xgb))
)
print(results)

# --- 12. Plot Predictions ---
results_plot <- tibble(
  Date = test$hour,
  Actual = y_test,
  Linear = pred_lm,
  RF = pred_rf,
  XGB = pred_xgb
)

results_plot %>%
  pivot_longer(-Date, names_to = "Model", values_to = "Price") %>%
  ggplot(aes(x = Date, y = Price, color = Model)) +
  geom_line(size = 1) +
  labs(title = "Ethereum Hourly Price Prediction",
       subtitle = "Comparison of Actual vs Predicted",
       y = "Price (USD)")
