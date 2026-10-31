# Credit Risk Prediction

I built a model that looks at a loan application and says if the applicant is a good or a bad credit risk. Missing a bad borrower costs more than turning away a good one, so the goal is to catch the bad ones at a reasonable cost.

Everything is in one notebook, analysis.ipynb. It goes from loading the data to the final test result, and ends with an executive summary.

## The data

I used the Statlog German Credit dataset from the UCI Machine Learning Repository. The file is in the data folder (data/german.data).

- 1,000 past loan applications
- 20 facts about each applicant, like checking account status, loan amount and duration, savings, credit history, purpose, job, housing and age
- the target is credit_risk. In the file 1 means good and 2 means bad, I changed it to 0 and 1
- 30% of the applicants are bad, so the classes are not balanced
- the file has no header and the values are separated by spaces, so the column names are added in the notebook
- most of the categorical columns use codes (A11, A12 and so on), I replaced them with their real meaning
- personal_status_sex holds two things in one column, so I split it into sex and marital_status
- there are no missing values and no duplicates

## What the notebook does

1. Splits the data 80/20 before looking at anything. The split is stratified and the test set is not touched until the end.
2. Cleans the data and adds two new features, monthly_installment_amount and credit_to_age_ratio.
3. Explores the data with plots and tests (chi-square and Mann-Whitney).
4. Puts the cleaning, log transformation, scaling and encoding in one pipeline, so the test set goes through the same steps.
5. Compares six models with 5-fold cross validation and tunes them: Logistic Regression, SVM, Naive Bayes, Decision Tree, Random Forest and XGBoost.
6. Picks the Random Forest, then looks at feature importance and a learning curve.
7. Sets the cut-off from the cost of the two kinds of mistakes and calibrates the probabilities.
8. Scores the test set once and gives 95% confidence intervals.

Near the end there is also a small logistic regression I wrote from scratch, compared with the scikit-learn one. It is only a side check and is not part of the pipeline.

## Result

The final model is the tuned Random Forest with sigmoid calibration. Applicants with a predicted risk of 17% or more are flagged. On the 200 applicants in the test set:

- it caught 54 of the 60 bad borrowers (recall 0.90)
- precision is 0.44, so a lot of the flagged applicants are good customers
- ROC-AUC is 0.80
- the cost per applicant is 0.50, against 0.70 if everyone is rejected and 1.50 if everyone is approved

The test set is small, so the intervals are wide (ROC-AUC 0.73 to 0.86).

## Things to keep in mind

- Only 60 bad applicants are in the test set, so every number has a wide margin of error.
- The cut-off depends on the 5 to 1 cost I assumed. If the real cost is lower, the cut-off should go up and fewer good applicants would be flagged.
- The model shows what goes with default, not what causes it.

## How to run it

You need Python 3.12 or newer and these packages: numpy, pandas, matplotlib, seaborn, scikit-learn (1.9 or newer), xgboost and notebook.

```
pip install numpy pandas matplotlib seaborn scikit-learn xgboost notebook
```

Open analysis.ipynb from the project folder and run all the cells from the top. The notebook reads the data from data/german.data. The tuning cell takes a few minutes.
