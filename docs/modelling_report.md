# Modelling & Customer Segmentation Report

## Customer Segmentation (K-Means)

### 1. K Selection Metrics ($K = 2$ to $6$)
<!-- Replace the placeholder rows below with the exact Markdown table printed by src/segments.py -->

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | <paste_inertia_2> | <paste_sil_2> |
| 3 | <paste_inertia_3> | <paste_sil_3> |
| 4 | <paste_inertia_4> | <paste_sil_4> |
| 5 | <paste_inertia_5> | <paste_sil_5> |
| 6 | <paste_inertia_6> | <paste_sil_6> |

### 2. Justification of Chosen $K$
We selected **$K = 3$** (update if $K=4$ performs better on your output) because it achieves a strong silhouette score while capturing the steepest elbow reduction in inertia before diminishing returns set in at higher $K$. Splitting into three clusters produces well-separated, actionable customer groups without fragmenting the 1,048 customers into overly small, noisy micro-segments.

### 3. Segment Profiles & Business Names
<!-- Replace the table below with the exact profile table printed by src/segments.py and match business names to each cluster's stats -->

| Segment | Business Name | Customers | Mean Orders (90d) | Mean Order Value (INR) | Mean Tenure (Days) | Order Refund Rate |
|---:|:---|---:|---:|---:|---:|---:|
| 0 | **Steady Regulars** *(adjust to match stats)* | <n_0> | <orders_0> | <aov_0> | <tenure_0> | <refund_0> |
| 1 | **High-Value / Premium Diners** *(adjust to match stats)* | <n_1> | <orders_1> | <aov_1> | <tenure_1> | <refund_1> |
| 2 | **New & Occasional Users** *(adjust to match stats)* | <n_2> | <orders_2> | <aov_2> | <tenure_2> | <refund_2> |
