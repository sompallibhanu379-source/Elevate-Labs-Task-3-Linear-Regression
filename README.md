# Task 3 · House price prediction

How much does it help to know more than the area of a house? Using all 12 inputs reduced the average absolute prediction error by **34.2%** on the same 109 test homes.

| Model | MAE | MSE | R² |
|---|---:|---:|---:|
| Area only | 1,474,748 | 3.6753 × 10¹² | 0.273 |
| All 12 inputs | 970,043 | 1.7543 × 10¹² | 0.653 |

![Regression line and predicted versus actual house prices](comparison.png)

The left plot shows why area alone is limited. Homes of similar size can sell for very different prices. On the right, points below the diagonal are underestimates. The model underestimates several of the most expensive houses.

## Method

The supplied Housing.csv matches the fields in the assignment's [suggested housing dataset](https://www.kaggle.com/datasets/harishkumardatalab/housing-price-prediction). All 545 rows passed checks for missing values and duplicates. The file gives no units, so values use the original scale.

1. Split once into 436 training and 109 test homes (80/20, seed 42).
2. Fit a one-hot encoder on training data only. It converts text into indicator columns. The reference levels are no for binary fields and furnished for furnishing status.
3. Train two scikit-learn LinearRegression models to predict price. The first uses area. The second uses all five numeric inputs and seven categorical inputs, giving 13 columns after encoding.
4. Compare MAE (average absolute error), MSE (average squared error) and R² on unseen homes. This comparison is for one split.

## Reading the coefficients

The simple equation is predicted price = 2,512,254.26 + 425.73 × area. A home with area 5,000 has a predicted price of about 4,640,903 using the unrounded model. Zero area falls outside the data, so the intercept has little practical meaning.

With all other inputs held fixed, the multiple model adds about 236 price units per extra area unit and about 224,842 per extra parking space. An unfurnished house has a prediction about 413,645 lower than a furnished one with otherwise identical inputs. These associations do not establish causation.

## Run locally

Use Python 3.11 or 3.12. Open Terminal in this folder and run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python regression.py
```

The script regenerates comparison.png, metrics.csv, coefficients.csv and predictions.csv. Each row_id is the zero-based row position in Housing.csv. See [eight interview questions and answers](Interview.md) for revision.
