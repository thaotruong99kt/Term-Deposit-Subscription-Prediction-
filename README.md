# Term Deposit Subscription Prediction

## Project Overview

This project was developed for our Data Mining course. We wanted to find out which information is more useful when predicting whether a bank customer will subscribe to a term deposit: customer demographics or previous interactions with marketing campaigns.

We used telephone marketing data from a Portuguese bank and compared Logistic Regression and Decision Tree models. We also included macroeconomic indicators to see whether economic conditions improve the predictions.

## Presented by:

Thi Thu Thao Truong

Huynh Ngoc Trinh Bui 

Phuong Ha Le 

## Research Question

Which group of variables predicts term deposit subscription better: customer demographics or campaign interactions?

Our initial hypothesis was that campaign variables would perform better because they contain information about how customers have responded to previous marketing activities.

## Dataset

We used the [Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) from the UCI Machine Learning Repository. The data comes from telephone marketing campaigns conducted by a Portuguese bank between May 2008 and November 2010.

| Description | Value |
| --- | --- |
| Original observations | 41,188 |
| Observations after cleaning | 41,176 |
| Original predictors | 20 |
| Target variable | `y` (yes or no) |
| Subscription rate after duplicate removal | 11.27% |

Only around 11% of customers subscribed to a term deposit. Because of this imbalance, we used F1 score and ROC AUC in addition to accuracy to evaluate our models.

## Data Preprocessing

We removed 12 duplicate observations and checked numerical variables for outliers using the interquartile range. We kept the extreme values that appeared to be valid observations.

We excluded `duration` because the length of a phone call is not known before the call takes place. Including it would give the model information that would not be available when selecting customers to contact.

We replaced `pdays = 999` with `-1` to represent customers who had not been contacted in a previous campaign. Unknown and very rare categories were grouped into an `other` category. We used one-hot encoding for categorical variables and standard scaling for numerical variables.

The data was split into 80% for training and 20% for testing using stratified sampling with `random_state=42`.

## Methodology

We trained both algorithms using the following three groups of variables.

| Feature group | Variables |
| --- | --- |
| Demographics | `age`, `job`, `marital`, `education`, `default`, `housing`, `loan` |
| Campaign | `contact`, `month`, `day_of_week`, `campaign`, `pdays`, `previous`, `poutcome` |
| Campaign + Macro | Campaign variables, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed` |

### Logistic Regression

We used `class_weight='balanced'` to account for the small proportion of customers who subscribed. We compared the three models and then tuned the Campaign + Macro model using `GridSearchCV` with three folds and ROC AUC as the scoring metric.

The best parameters were `C=1`, `penalty='l2'` and `solver='liblinear'`. We also examined the coefficients to understand which variables were associated with a higher or lower probability of subscription.

### Decision Tree

We used the same three groups of variables for the Decision Tree models. The maximum tree depth was set to 6, with a minimum of 15 observations per leaf. We examined feature importance and the tree structure to understand how the models made their predictions.

## Results

The table below shows the results from the test set recorded in our notebook.

| Model | Feature group | Accuracy | F1 score | ROC AUC |
| --- | --- | ---: | ---: | ---: |
| Logistic Regression | Demographics | 0.5892 | 0.2583 | 0.6510 |
| Logistic Regression | Campaign | 0.8485 | 0.4338 | 0.7546 |
| Logistic Regression | Campaign + Macro | 0.8331 | **0.4639** | **0.8012** |
| Decision Tree | Demographics | 0.8865 | 0.0469 | 0.6555 |
| Decision Tree | Campaign | 0.8962 | 0.2916 | 0.7277 |
| Decision Tree | Campaign + Macro | **0.9020** | 0.3412 | 0.8004 |

For both algorithms, the models using campaign information performed better in terms of ROC AUC and F1 score than the models using demographics alone. Adding macroeconomic variables increased ROC AUC to around 0.80.

The Decision Tree had the highest accuracy, but Logistic Regression had a higher F1 score. Given the imbalance in our dataset, we considered F1 score and ROC AUC more informative than accuracy alone.

After tuning the Logistic Regression model with campaign and macroeconomic variables, we obtained a cross-validation ROC AUC of 0.7913 and a test ROC AUC of 0.8012.

## Main Findings

Customers' previous responses to marketing campaigns and the time since their last contact were useful predictors of subscription. Economic variables, particularly employment indicators and the three-month Euribor rate, also contributed to the models' performance.

Our results support the initial hypothesis that campaign interactions are more useful for predicting subscription than demographic characteristics alone. They also suggest that the economic environment should be taken into account when planning marketing campaigns.

From a business perspective, a bank could use these findings to prioritize customers who are more likely to subscribe instead of relying only on age, occupation or other personal characteristics. However, our analysis measures predictive relationships and does not establish causality or actual improvements in campaign profitability.

## Repository Structure

```text
.
├── README.md
├── bank-additional-full.csv
├── bank-additional-names.txt
├── Predict Term Deposit Subscription - final.ipynb
└── Project Presentation_Data Mining_Term Deposit.pdf
```

[**Jupyter Notebook**](Predict%20Term%20Deposit%20Subscription%20-%20final.ipynb): Full analysis, preprocessing, model training and evaluation, including ROC curves, confusion matrices and feature importance plots.

[**Project Presentation**](Project%20Presentation_Data%20Mining_Term%20Deposit.pdf): Summary of our research, results and recommendations.

[**Dataset Documentation**](bank-additional-names.txt): Description of the variables and original data source.

## Tools and Libraries

Python 3.10, Jupyter Notebook, pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, ydata-profiling and ipywidgets.

## How to Run

1. Clone or download the repository.
2. Open a terminal in the project directory and install the required packages:

   ```bash
   python -m pip install pandas numpy scipy scikit-learn matplotlib seaborn ydata-profiling ipywidgets jupyter
   ```

3. Open the notebook:

   ```bash
   jupyter notebook "Predict Term Deposit Subscription - final.ipynb"
   ```

4. Run all cells in order. The CSV file should be in the same directory as the notebook.

We used Python 3.10.19. The original project does not specify exact package versions.

## Limitations and Further Research

One limitation is that we used a random stratified split even though the original data is ordered by date. In future work, we would like to test the models on later campaigns to see how well they perform over time.

We would also like to compare our results with Random Forest, XGBoost and LightGBM, and test different classification thresholds based on marketing costs and expected returns.

Before using these models in practice, it would be necessary to check whether all variables are available at the time of customer selection, whether predicted probabilities are well calibrated and whether performance differs across customer groups.

## References

Moro, S., Cortez, P., & Rita, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing*. Decision Support Systems. [DOI: 10.1016/j.dss.2014.03.001](https://doi.org/10.1016/j.dss.2014.03.001).

[UCI Machine Learning Repository: Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
