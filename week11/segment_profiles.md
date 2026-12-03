# Customer Segment Profiles

Segments were built with K-Means (k = 4) on scaled MonthlyCharges and TotalCharges. Tenure was kept out of clustering and used as a prediction feature.

| Segment | Customers | Share | Avg tenure (months) | Avg monthly | Avg total | Churn rate | Revenue share |
|---|---|---|---|---|---|---|---|
| Premium Spenders | 137 | 27% | 35.5 | 158 | 5,877 | 16.8% | 38% |
| Rising Spenders | 123 | 25% | 36.1 | 155 | 2,095 | 11.4% | 34% |
| Budget Conscious | 124 | 25% | 37.4 | 67 | 2,435 | 7.3% | 15% |
| Loyal Value Seekers | 116 | 23% | 37.3 | 67 | 6,502 | 6.0% | 14% |

## Premium Spenders

- **Size:** 137 customers (27% of the base), 38% of monthly revenue
- **Spending:** average monthly bill 158, average lifetime spend 5,877
- **Churn:** 23 churners (16.8%)
- **Month-to-month contracts:** 31% | **Senior citizens:** 47% | **Paperless billing:** 53%
- **Top churn drivers:** Tenure, TotalCharges, MonthlyCharges
- **Tuned segment model (out-of-fold):** F1 0.92, recall 0.96, precision 0.88, ROC-AUC 0.99
- **Global model on this segment:** F1 0.89 | **Recommended:** Segment RF (tuned)

**Strategy:**
- Highest churn rate and highest value: the top priority for retention.
- Assign an account manager and run a loyalty programme with premium perks.
- Offer a discounted 1- or 2-year contract to lock in revenue.
- Review the first-year experience; churn happens early, so onboard new premium customers carefully.

## Rising Spenders

- **Size:** 123 customers (25% of the base), 34% of monthly revenue
- **Spending:** average monthly bill 155, average lifetime spend 2,095
- **Churn:** 14 churners (11.4%)
- **Month-to-month contracts:** 35% | **Senior citizens:** 45% | **Paperless billing:** 43%
- **Top churn drivers:** Tenure, MonthlyCharges, TotalCharges
- **Tuned segment model (out-of-fold):** F1 0.82, recall 1.00, precision 0.70, ROC-AUC 0.98
- **Global model on this segment:** F1 0.71 | **Recommended:** Segment RF (tuned)

**Strategy:**
- High monthly bills but lower lifetime spend; watch for bill shock.
- Proactively review their plan and offer right-sizing before they leave.
- Move month-to-month customers onto annual contracts with a small incentive.

## Budget Conscious

- **Size:** 124 customers (25% of the base), 15% of monthly revenue
- **Spending:** average monthly bill 67, average lifetime spend 2,435
- **Churn:** 9 churners (7.3%)
- **Month-to-month contracts:** 35% | **Senior citizens:** 54% | **Paperless billing:** 51%
- **Top churn drivers:** Tenure, Contract_One year, PaperlessBilling_Yes
- **Tuned segment model (out-of-fold):** F1 0.78, recall 0.78, precision 0.78, ROC-AUC 0.99
- **Global model on this segment:** F1 0.76 | **Recommended:** Segment RF (tuned)

**Strategy:**
- Price-sensitive customers with low revenue per head.
- Use low-cost automated retention: emails, reminders and bundle offers.
- Upsell carefully to value add-ons; avoid expensive one-to-one campaigns.

## Loyal Value Seekers

- **Size:** 116 customers (23% of the base), 14% of monthly revenue
- **Spending:** average monthly bill 67, average lifetime spend 6,502
- **Churn:** 7 churners (6.0%)
- **Month-to-month contracts:** 34% | **Senior citizens:** 54% | **Paperless billing:** 47%
- **Top churn drivers:** Tenure, Contract_Two year, MonthlyCharges
- **Tuned segment model (out-of-fold):** F1 0.50, recall 0.71, precision 0.39, ROC-AUC 0.94
- **Global model on this segment:** F1 0.62 | **Recommended:** Global RF (tuned)

**Strategy:**
- Lowest churn and strong lifetime value: protect, don't over-spend.
- Thank-you rewards and referral bonuses to turn them into advocates.
- Cross-sell gently; they respond to value, not premium pricing.
