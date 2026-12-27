# ML-TASK_1 · Sales Prediction with Linear Regression

Can quantity and discount alone predict the sales amount for an order line? This project tests that question on 9,994 Superstore records using Python, pandas and scikit-learn.

**Key finding** — The model explained only **3.49%** of the variation in test sales. Its predictions differed from actual sales by **274.01** on average, in the same monetary units as `Sales`.

| Model | Training rows | Test rows | MAE | R² |
| --- | ---: | ---: | ---: | ---: |
| Linear regression | 7,495 | 2,499 | 274.0092 | 0.0349 |

## Dataset

`Superstore.csv` contains 21 columns covering orders, customers, locations, products and financial results. Each row represents one order line. Multiple rows can share an order ID.

| Column | Role | Meaning |
| --- | --- | --- |
| `Quantity` | Input | Number of items on the order line |
| `Discount` | Input | Fraction discounted, such as 0.20 for 20% |
| `Sales` | Target | Sales amount for the order line |

## Run the notebook

**Google Colab** — Upload `Superstore.csv` to the session's Files panel. The code below uses `/content/Superstore.csv`.

**Local Jupyter Notebook** — Install the dependencies and start Jupyter from the folder containing the CSV.

```bash
python -m pip install pandas scikit-learn notebook
python -m notebook
```

Create a Python notebook, change the path in step 2 to `"Superstore.csv"`, and run the following cells in order. Keep the original CSV row order to reproduce the reported split.

## Inspect the data

### 1. Import libraries

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
```

### 2. Load the CSV

```python
df = pd.read_csv("/content/Superstore.csv", encoding="windows-1252")
```

### 3. Preview the first five rows

```python
df.head()
```

Both previews show selected columns from the 21-column notebook output.

| Row ID | Order ID | Category | Sales | Quantity | Discount | Profit |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | CA-2016-152156 | Furniture | 261.9600 | 2 | 0.00 | 41.9136 |
| 2 | CA-2016-152156 | Furniture | 731.9400 | 3 | 0.00 | 219.5820 |
| 3 | CA-2016-138688 | Office Supplies | 14.6200 | 2 | 0.00 | 6.8714 |
| 4 | US-2015-108966 | Furniture | 957.5775 | 5 | 0.45 | -383.0310 |
| 5 | US-2015-108966 | Office Supplies | 22.3680 | 2 | 0.20 | 2.5164 |

### 4. Preview the last five rows

```python
df.tail()
```

| Row ID | Order ID | Category | Sales | Quantity | Discount | Profit |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 9990 | CA-2014-110422 | Furniture | 25.248 | 3 | 0.20 | 4.1028 |
| 9991 | CA-2017-121258 | Furniture | 91.960 | 2 | 0.00 | 15.6332 |
| 9992 | CA-2017-121258 | Technology | 258.576 | 2 | 0.20 | 19.3932 |
| 9993 | CA-2017-121258 | Office Supplies | 29.600 | 4 | 0.00 | 13.3200 |
| 9994 | CA-2017-119914 | Office Supplies | 243.160 | 2 | 0.00 | 72.9480 |

### 5. Check the dataset dimensions

```python
df.shape
```

```text
(9994, 21)
```

### 6. Inspect data types and non-null counts

```python
df.info()
```

All 21 columns had 9,994 non-null entries in the reported run.

| Data type | Count | Columns |
| --- | ---: | --- |
| int64 | 3 | Row ID, Postal Code, Quantity |
| float64 | 3 | Sales, Discount, Profit |
| object | 15 | Order ID, Order Date, Ship Date, Ship Mode, Customer ID, Customer Name, Segment, Country, City, State, Region, Product ID, Category, Sub-Category, Product Name |

### 7. Check for missing values

```python
df.isnull().sum()
```

Every column returned zero missing values.

### 8. Check for duplicate rows

```python
df.duplicated()
```

The notebook displayed a Boolean flag for each row. The preview omitted the middle rows, so the total duplicate count is unknown. To count exact duplicates, run `df.duplicated().sum()`. This comparison includes `Row ID`.

## Train the model

### 9. Select features and target

```python
X = df[["Quantity", "Discount"]]
y = df["Sales"]
```

### 10. Split the data into training and test sets

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
```

```text
Training data: (7495, 2)
Testing data: (2499, 2)
```

### 11. Fit the linear regression model

```python
model = LinearRegression()
model.fit(X_train, y_train)
print("Model trained successfully!")
```

```text
Model trained successfully!
```

## Evaluate the model

### 12. Predict sales and measure test performance

```python
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

print("\nActual vs Predicted Sales:")
print(results.head(10))
```

**Reported notebook output**

```text
Model Evaluation:
Mean Absolute Error: 274.0091713733989
R2 Score: 0.034867376776132164
```

| Test sample | Actual sales | Predicted sales |
| ---: | ---: | ---: |
| 0 | 563.808 | 229.683323 |
| 1 | 36.672 | 123.634841 |
| 2 | 37.300 | 147.249724 |
| 3 | 212.058 | 164.851640 |
| 4 | 171.288 | 176.659082 |
| 5 | 99.136 | 229.683323 |
| 6 | 340.182 | 153.044198 |
| 7 | 17.380 | 147.249724 |
| 8 | 22.620 | 64.597631 |
| 9 | 71.632 | 600.853012 |

## What the results mean

Rows 1 and 3 illustrate the model's main limitation. Both contain two items with no discount. The bookcase sold for **261.96** and the address labels sold for **14.62**. With identical inputs, the model must predict the same amount for both.

The **mean absolute error (MAE)** measures the average size of a prediction error across all 2,499 test rows. The **R² score** shows that the model reduced squared error by about 3.49% compared with predicting the test-set mean for every row. These results make the model a useful baseline, but its estimates are weak for individual order lines.

## Next steps

- Add product category and sub-category so the model can distinguish different types of items.
- Test a catalog price available before prediction. Computing price from the target sales amount would leak the answer into the inputs.
- Compare each change on the same test split using MAE and R². Include a simple baseline that predicts the median training sale for every row to benchmark MAE.
