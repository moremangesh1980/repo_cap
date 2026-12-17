# Exploratory Data Analysis (EDA) Findings

## (a) Five-Number Summary & Skewness

| Feature              |   Min |     Q1 |   Median |    Q3 |   Max |   Skewness |
|:---------------------|------:|-------:|---------:|------:|------:|-----------:|
| order_value_inr      |  95   | 244.75 |    312   | 430   |  8874 |     12.342 |
| delivery_distance_km |   0.4 |   2.4  |      3.7 |   5.4 |    14 |      1.059 |
| actual_delivery_min  |  13   |  39    |     49   |  59   |   290 |      2.629 |
| restaurant_rating    |   2.5 |   3.7  |      4.1 |   4.4 |     5 |     -0.139 |

- **Most Skewed Feature:** `order_value_inr` is the most skewed of the four features (skewness = `12.342`, right-skewed (positively skewed)), because its upper tail stretches far above the median due to extreme high-value observations.

## (b) Outlier Counts (1.5 × IQR Rule)

| Feature              |     Q1 |    Q3 |    IQR |   Lower Fence |   Upper Fence |   Outlier Count |   Outlier (%) |
|:---------------------|-------:|------:|-------:|--------------:|--------------:|----------------:|--------------:|
| order_value_inr      | 244.75 | 430   | 185.25 |        -33.12 |        707.88 |             421 |         10.32 |
| delivery_distance_km |   2.4  |   5.4 |   3    |         -2.1  |          9.9  |             106 |          2.6  |
| actual_delivery_min  |  39    |  59   |  20    |          9    |         89    |             108 |          2.65 |
| restaurant_rating    |   3.7  |   4.4 |   0.7  |          2.65 |          5.45 |              13 |          0.33 |

## (c) Numeric Feature Correlations with `refund_requested`

| Feature              |   Correlation with refund_requested |   Abs Correlation |
|:---------------------|------------------------------------:|------------------:|
| actual_delivery_min  |                              0.3343 |            0.3343 |
| restaurant_rating    |                             -0.1204 |            0.1204 |
| order_hour           |                              0.0769 |            0.0769 |
| items_count          |                              0.0512 |            0.0512 |
| orders_last_90d      |                             -0.0337 |            0.0337 |
| avg_order_value_inr  |                              0.0334 |            0.0334 |
| delivery_distance_km |                              0.0197 |            0.0197 |
| promised_eta_min     |                              0.017  |            0.017  |
| customer_tenure_days |                             -0.0154 |            0.0154 |
| customer_age         |                             -0.0062 |            0.0062 |
| order_value_inr      |                              0.0004 |            0.0004 |

## (d) Refund Rate (%) by Category

### By `city_tier`

| city_tier   |   Total_Orders |   Refund_Count |   Refund_Rate_Pct |
|:------------|---------------:|---------------:|------------------:|
| Tier-2      |            838 |            110 |             13.13 |
| Metro       |           3242 |            326 |             10.06 |

### By `payment_mode`

| payment_mode     |   Total_Orders |   Refund_Count |   Refund_Rate_Pct |
|:-----------------|---------------:|---------------:|------------------:|
| Cash on Delivery |            696 |             84 |             12.07 |
| Wallet           |            418 |             48 |             11.48 |
| Card             |            758 |             83 |             10.95 |
| UPI              |           2208 |            221 |             10.01 |

### By `weather`

| weather   |   Total_Orders |   Refund_Count |   Refund_Rate_Pct |
|:----------|---------------:|---------------:|------------------:|
| Rain      |            781 |            113 |             14.47 |
| Clear     |           3299 |            323 |              9.79 |
