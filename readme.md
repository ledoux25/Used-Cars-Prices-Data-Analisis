# What Drives the Price of a Used Car?
This project analyzes 400,000+ used car entries to identify the main factors that drive used car prices. The analysis uses the CRISP-DM framework and delivers  recommendations to a used car dealership looking to fine-tune their inventory.

---
## Dataset
- **Source:** Kaggle Used Car Dataset
- **Original size:** 3 million listings
- **Working size:** 417,000 listings after cleaning
- **Target variable:** `price`
- **Features:** manufacturer, condition, cylinders, fuel type, 
  odometer, transmission, drive type, vehicle type, 
  paint color, state, age

---

## CRISP-DM Process

### 1. Business Understanding
Identify key drivers of used car prices to guide inventory decisions for a used car dealership.

### 2. Data Understanding
- 426,880 listings with 18 original features
- Significant missing data in `size` (72%), `condition` (41%), 
  `cylinders` (41%)
- Price, year and odometer contained extreme outliers ($0 to billions)
- Too many unique model names making it a usless metric in predictions
- Too many region compared to states to relate with 

### 3. Data Preparation
- Dropped irrelevant columns:
| Column | Reason |
|--------|--------|
| `id` | Unique identifier, no predictive value |
| `VIN` | Unique identifier, no predictive value |
| `size` | 72% missing, not recoverable |
| `model` | 29,650 unique values, too high cardinality to encode reliably |
| `region` | 404 unique values, `state` captures geography better |
- Filtered price to realistic range: $500–$100,000 (initially did 90k but luxury cars were kicked out)
- Filtered odometer: 1–400,000 miles
- replaced missing categorical values with `'unknown'`
- Removed old cars (age > 46 years)
- Got rid of all null values

### 4. Modeling
Three regression models were trained and evaluated:

| Model | RMSE | R² |
|-------|------|-----|
| Linear Regression | $8,289.44 | 0.6647 |
| Ridge Regression | $8,289.44 | 0.6647 |
| Lasso Regression | $8,289.21 | 0.6647 |

**Selected Model:** Linear Regression  
**Why RMSE & R²:** RMSE tells us average prediction error 
in dollars, good for a business audience. R² tells us 
how much price variation our model explains.

### 5. Evaluation
- Lasso Regression selected as best model (alpha=0.1)
- R² of 0.6647, model explains 66.5% of price variation
- RMSE of $7,887.46, average prediction error
- Consistent cross-validation scores confirm no overfitting
- All three models performed similarly, showing the large 
  dataset  reduces overfitting risk

---


##  Key Findings

### What INCREASES price:
| Factor | Price Impact |
|--------|-------------|
| Ferrari | +$69,000 |
| 12-cylinder engine | +$20,000 |
| Tesla | +$13,000 |
| Aston-Martin | +$13,000 |
| Diesel fuel | +$12,000 |
| Porsche | +$11,000 |

### What DECREASES price:
| Factor | Price Impact |
|--------|-------------|
| Fiat | -$7,000 |
| Mitsubishi | -$5,000 |
| 3-cylinder engine | -$4,500 |
| Kia | -$4,000 |
| Hyundai | -$3,500 |

---

##  Recommendations to the Dealership

1. **Stock luxury & performance brands** — Ferrari, Porsche, 
   Tesla, and Aston-Martin command significant premiums
2. **Prioritize diesel trucks and SUVs** — diesel adds ~$12,000 
   to vehicle value
3. **Focus on 6+ cylinder vehicles** — higher cylinder counts 
   strongly correlate with higher prices
4. **Invest in EV inventory** — Tesla carries a $13,000 premium 
   and EV demand is growing
5. **Avoid over-stocking economy brands** — Kia, Hyundai, and 
   Mitsubishi compress margins

---

##  Model Limitations
- Model explains 66.9% of price variance — remaining 33.1% 
  is driven by factors not in the dataset
- Missing data: accident history, service records, 
  number of owners
- Linear models may miss non-linear price relationships

---

##  Next Steps
- Collect richer vehicle history data
- Explore advanced models (Random Forest, XGBoost)
- Retrain model every 6 months as market conditions shift
- Use model to flag underpriced vehicles at auctions
- collect data on more recent cars

---

## Libraries Used
```python
pandas, numpy, matplotlib, seaborn,
scikit-learn (LinearRegression, Ridge, Lasso,
GridSearchCV, Pipeline, ColumnTransformer)
```

---

## Repository Structure
```
├── README.md
├── notebook.ipynb
├── images/
└── data/
    └── vehicles.csv