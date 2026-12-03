# Data Dictionary

All three datasets are in `data/raw/`. They are validated automatically by `src/validation.py` before any training.

## customer_churn.csv (500 rows)

| Column | Type | Allowed values | Description |
|---|---|---|---|
| CustomerID | string | unique | Customer identifier |
| Tenure | int | 0 to 120 | Months the customer has been with the company |
| MonthlyCharges | float | > 0 | Current monthly bill |
| TotalCharges | float | ≥ 0 | Total billed to date |
| Contract | category | Month-to-month, One year, Two year | Contract type |
| PaymentMethod | category | Credit Card, Bank Transfer, Electronic Check | How the customer pays |
| PaperlessBilling | category | Yes, No | Receives electronic bills |
| SeniorCitizen | int | 0, 1 | 1 = senior citizen |
| **Churn** | int | 0, 1 | **Target.** 1 = customer left (10.6% of rows) |

## house_prices.csv (300 rows)

| Column | Type | Allowed values | Description |
|---|---|---|---|
| Property_ID | string | unique | Property identifier |
| Area | int | sq ft | Floor area |
| Bedrooms | int | 1 to 5 | Number of bedrooms |
| Bathrooms | int | 1 to 3 | Number of bathrooms |
| Age | int | years | Age of the building |
| Location | category | Rural, Suburb, City Center | Area of the property |
| Property_Type | category | House, Villa, Apartment | Kind of property |
| **Price** | int | currency | **Target.** Sale price |

## sales_data.csv (100 rows, 2024-01-01 to 2024-04-09)

| Column | Type | Allowed values | Description |
|---|---|---|---|
| Date | date | daily | Order date (one order per day) |
| Product | category | Phone, Laptop, Tablet, Headphones, Monitor | Product sold |
| Quantity | int | 1 to 9 | Units in the order |
| Price | int | currency | Unit price |
| Customer_ID | string | 100 unique | Customer identifier (no repeat customers) |
| Region | category | North, South, East, West | Sales region |
| Total_Sales | int | currency | Quantity × Price (checked by validation) |

## Quality checks run on every dataset

- All required columns present
- No missing values
- No duplicate IDs
- Categorical values within the allowed set
- Numeric values within sensible ranges
- Business rule: `Total_Sales == Quantity × Price`
