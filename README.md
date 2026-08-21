# Customer Churn Prediction using Logistic Regression

A machine learning classification project that predicts whether a telecom customer is likely to churn using Logistic Regression.

This project was developed to understand and implement a complete machine learning workflow, including data cleaning, preprocessing, categorical encoding, feature scaling, class imbalance handling, regularization, hyperparameter tuning, cross-validation, model evaluation, threshold analysis, and model persistence.

The final model achieved **75% accuracy**, with a **0.61 F1-score for the churn class** and **0.77 recall for the churn class**.

Although the model achieved moderate performance rather than an exceptional score, the main objective of this project was to gain practical experience with the complete machine learning workflow and understand the challenges involved in applying machine learning to a real-world customer churn dataset.

---

## Project Overview

Customer churn is an important business problem in the telecommunications industry.

When customers leave a company, businesses lose recurring revenue and may need to spend additional resources acquiring new customers. A churn prediction model can help identify customers who may be likely to leave so that appropriate retention strategies can be considered.

In this project, customer demographic information, subscribed services, contract details, payment methods, tenure, monthly charges, and total charges were used to predict whether a customer would churn.

### Target Variable

- `0` → Customer did not churn
- `1` → Customer churned

---

## Dataset

The project uses the **Telco Customer Churn** dataset.

### Dataset Size

- Original records: **7,043**
- Records after cleaning: **7,032**
- Features after preprocessing and one-hot encoding: **31**
- Test samples: **2,110**

The dataset contains information related to:

- Customer demographics
- Tenure
- Contract type
- Phone services
- Internet services
- Online security and support services
- Payment methods
- Monthly charges
- Total charges
- Customer churn

The target variable is imbalanced, with more customers who did not churn than customers who churned.

Because of this imbalance, accuracy alone is not sufficient for evaluating the model. Precision, recall, F1-score, and the confusion matrix were also considered.

---

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

---

## Machine Learning Workflow

```text
Dataset
   ↓
Data Inspection
   ↓
Data Cleaning
   ↓
Feature Selection
   ↓
Categorical Encoding
   ↓
Train-Test Split
   ↓
Feature Scaling
   ↓
Logistic Regression
   ↓
Class Imbalance Handling
   ↓
Hyperparameter Tuning
   ↓
Cross-Validation
   ↓
Model Evaluation
   ↓
Threshold Analysis
   ↓
Model Persistence
```

---

# Data Preprocessing

## 1. Removing Customer ID

The `customerID` column was removed because it is an identifier rather than a meaningful predictive feature.

```python
df = df.drop('customerID', axis=1)
```

Using an identifier as a feature would not provide meaningful information about customer churn.

---

## 2. Converting TotalCharges

The `TotalCharges` column was initially stored as a string/object data type even though it represents a numerical quantity.

It was converted to numeric using:

```python
df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'],
    errors='coerce'
)
```

Using `errors='coerce'` converts invalid values into `NaN`, allowing them to be identified and handled during preprocessing.

This was an important data-cleaning step because machine learning algorithms require numerical input for numerical features.

---

## 3. Categorical Encoding

Categorical variables were converted into numerical features using one-hot encoding.

```python
pd.get_dummies(
    modify_df,
    drop_first=True,
    dtype=int
)
```

### Why `drop_first=True`?

When categorical variables are converted into dummy variables, one category can be represented by the absence of the remaining dummy variables.

Removing one category reduces redundant information and prevents unnecessary dummy variables.

After preprocessing and one-hot encoding, the dataset contained **31 features**.

---

## 4. Train-Test Split

The dataset was divided into training and testing sets using a **70/30 split**.

The training set was used for model training and hyperparameter tuning, while the test set was kept separate for final evaluation.

The final evaluation was performed on **2,110 unseen test samples**.

---

## 5. Feature Scaling

Feature scaling was performed using `StandardScaler`.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

The scaler was fitted only on the training data.

The same fitted scaler was then used to transform the test data.

This prevents information from the test set from influencing the scaling process.

---

# Logistic Regression

Logistic Regression was selected because the target variable is binary:

- `0` → Did not churn
- `1` → Churned

The model was configured as:

```python
LogisticRegression(
    solver='saga',
    max_iter=1000,
    class_weight='balanced'
)
```

---

## Why SAGA?

The `saga` solver was selected because it supports the regularization techniques explored during hyperparameter tuning:

- L1
- L2
- ElasticNet

This allowed different regularization strategies to be compared using `GridSearchCV`.

---

# Class Imbalance Handling

The dataset contains more non-churn customers than churn customers.

To give greater importance to the minority churn class, the model used:

```python
class_weight='balanced'
```

This automatically adjusts the class weights based on the class distribution in the training data.

The purpose was to improve the model's ability to identify customers who are actually likely to churn.

This is particularly important for churn prediction because correctly identifying potential churners can be more useful than simply maximizing overall accuracy.

---

# Regularization

Three regularization strategies were explored:

### L1 Regularization

L1 regularization can encourage some feature coefficients to become zero, which can effectively perform feature selection.

### L2 Regularization

L2 regularization penalizes large coefficients and helps control model complexity.

### ElasticNet

ElasticNet combines both L1 and L2 regularization.

Exploring these regularization techniques allowed different approaches to controlling model complexity to be compared.

---

# Hyperparameter Tuning

`GridSearchCV` was used to search for suitable Logistic Regression hyperparameters.

The search included:

- L1 regularization
- L2 regularization
- ElasticNet regularization
- Different values of `C`
- Different values of `l1_ratio`

The parameter search was:

```python
C = np.logspace(-4, 4, 9)

l1_ratio = np.linspace(0.1, 0.9, 5)

param_grid = [
    {
        'penalty': ['l1', 'l2'],
        'C': C
    },
    {
        'penalty': ['elasticnet'],
        'C': C,
        'l1_ratio': l1_ratio
    }
]
```

This resulted in:

- **63 parameter combinations**
- **5-fold cross-validation**
- **315 total model fits**

The purpose of hyperparameter tuning was to find a better combination of regularization and model complexity instead of relying only on default Logistic Regression parameters.

---

# Cross-Validation

Five-fold cross-validation was used during hyperparameter tuning.

The training data was divided into five folds.

For each parameter combination:

1. Four folds were used for training.
2. One fold was used for validation.
3. The process was repeated five times.
4. The validation results were averaged.

This provides a more reliable estimate of model performance during model selection than relying on a single validation split.

---

# Model Evaluation

The final selected model was evaluated on **2,110 unseen test samples**.

The primary evaluation metrics were:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Because this is an imbalanced classification problem, particular attention was given to the performance of the **churn class (Class 1)**.

---

## Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| 0 - No Churn | 0.91 | 0.74 | 0.81 | 1580 |
| 1 - Churn | 0.50 | 0.77 | 0.61 | 530 |

---

## Overall Results

| Metric | Score |
|---|---:|
| Accuracy | **0.75** |
| Macro F1 | **0.71** |
| Weighted F1 | **0.76** |
| Churn Precision | **0.50** |
| Churn Recall | **0.77** |
| Churn F1 | **0.61** |

---

# Confusion Matrix

```text
[[1166,  414],
 [ 120,  410]]
```

The confusion matrix can be interpreted as:

```text
                 Predicted
                0        1

Actual  0     1166     414
        1      120     410
```

### Interpretation

- **True Negatives:** 1166
- **False Positives:** 414
- **False Negatives:** 120
- **True Positives:** 410

The model correctly identified **410 of the 530 actual churn customers**.

This corresponds to a churn recall of approximately **77%**.

However, the model also incorrectly classified **414 non-churning customers as churners**, which contributed to the relatively low churn precision of **50%**.

---

# Result Interpretation

The final Logistic Regression model achieved approximately **75% accuracy** on the unseen test set.

For the churn class:

- Precision: **0.50**
- Recall: **0.77**
- F1-score: **0.61**

The relatively high recall means that the model was able to identify a substantial proportion of customers who actually churned.

However, the lower precision means that many customers predicted as churners did not actually churn.

Therefore, the model should be considered a **reasonable baseline rather than a production-ready churn prediction system**.

The moderate performance also demonstrates an important aspect of real-world machine learning: model performance depends heavily on the available data, feature representation, class distribution, model assumptions, and the characteristics of the problem.

---

# Threshold Analysis

Logistic Regression produces probabilities for each class.

The probability of the positive class can be obtained using:

```python
y_prob = grid_model.predict_proba(X_test_scaled)[:, 1]
```

The default classification threshold is generally `0.50`.

```python
y_pred = (y_prob >= 0.50).astype(int)
```

A lower threshold can classify more customers as potential churners.

For example:

```python
threshold = 0.40

y_pred_40 = (y_prob >= threshold).astype(int)
```

The project explored multiple thresholds:

```text
0.20
0.25
0.30
0.35
0.40
0.45
0.50
```

At a threshold of **0.40**, the model produced:

```text
[[1025, 555],
 [  89, 441]]
```

with approximately:

- Accuracy: **0.69**
- Churn Precision: **0.44**
- Churn Recall: **0.83**
- Churn F1-score: **0.58**

This demonstrated the precision-recall trade-off.

Lowering the threshold increased churn recall from the default result but also increased false positives and reduced precision.

Threshold analysis was therefore used as an exploratory analysis to understand how changing the decision boundary affects model behavior.

---

# Why the Performance Is Moderate

The model's performance should be interpreted in the context of the dataset and the algorithm.

Several factors can influence churn prediction performance:

- Class imbalance
- Available features
- Feature representation
- Relationships between customer attributes and churn
- Overlap between churn and non-churn customers
- Noise within the dataset
- Limitations of a linear decision boundary

Logistic Regression is a linear classification algorithm.

If the underlying relationships between customer features and churn are strongly non-linear or contain complex interactions, other algorithms may be able to capture those relationships more effectively.

Therefore, this Logistic Regression model provides a useful **baseline** for future model comparisons.

---

# What I Learned

The most valuable outcome of this project was not achieving a perfect performance score, but gaining practical experience with the complete machine learning workflow.

Through this project, I learned and practiced:

- Understanding a real-world dataset
- Data inspection
- Data cleaning
- Handling incorrect data types
- Converting `TotalCharges` from string to numeric
- Handling invalid values
- Removing irrelevant identifier columns
- One-hot encoding
- Understanding `drop_first`
- Train-test splitting
- Feature scaling
- Using `StandardScaler`
- Logistic Regression
- L1 regularization
- L2 regularization
- ElasticNet regularization
- Understanding the `C` hyperparameter
- Understanding `l1_ratio`
- Handling class imbalance
- Using `class_weight='balanced'`
- Hyperparameter tuning using `GridSearchCV`
- Five-fold cross-validation
- Model selection
- Confusion matrix interpretation
- Precision
- Recall
- F1-score
- Understanding precision-recall trade-offs
- Classification thresholds
- Probability-based predictions
- Saving models using Joblib
- Loading saved machine learning models

One of the biggest lessons from this project was that machine learning is not simply about achieving the highest possible accuracy.

Data quality, preprocessing, feature representation, class distribution, model selection, hyperparameter tuning, and evaluation metrics all have a major impact on the final result.

Working through these challenges helped me understand the practical side of machine learning beyond simply fitting a model and checking its accuracy.

---

# Model Persistence

The trained model was saved using Joblib so that it could be reused without retraining.

```python
from joblib import dump

dump(
    grid_model,
    'Customer Churn Prediction using Logistic Regression.joblib'
)
```

The saved model can later be loaded using:

```python
from joblib import load

loaded_model = load(
    'Customer Churn Prediction using Logistic Regression.joblib'
)
```

This allows the trained model to be reused for future predictions without performing the complete training process again.

---

# Project Structure

```text
Customer-Churn-Prediction/
│
├── Logistic Project.ipynb
├── Customer Churn Prediction using Logistic Regression.joblib
├── README.md
└── .gitignore
```

---

# Limitations

This project has several limitations.

### 1. Logistic Regression is a Linear Model

Logistic Regression primarily learns a linear decision boundary.

Customer churn can involve complex relationships and interactions between variables that may not be fully captured by a linear model.

### 2. Moderate Predictive Performance

The final model achieved:

- Accuracy: **75%**
- Churn F1-score: **0.61**

Therefore, the model should be treated as a learning project and baseline rather than a production-ready business solution.

### 3. False Positives

The model produced a relatively high number of false positives.

This resulted in a churn precision of **50%**.

### 4. Dataset Limitations

The available features may not contain all of the information needed to accurately predict customer behavior.

Real-world churn prediction could benefit from additional information such as:

- Customer interaction history
- Customer service complaints
- Usage patterns
- Billing history
- Previous retention offers
- Customer satisfaction information

---

# Future Improvements

Possible future improvements include:

- Feature engineering
- Feature selection
- Exploring interaction features
- ROC-AUC analysis
- Precision-Recall curve analysis
- More systematic threshold optimization
- Comparing Logistic Regression with Random Forest
- Comparing other tree-based models
- Exploring gradient boosting models
- Further hyperparameter optimization
- Model calibration
- Building a complete preprocessing and prediction pipeline
- Model deployment
- Developing an API for real-time churn prediction
- Comparing multiple classification algorithms using the same evaluation metrics

A useful next step would be to compare this Logistic Regression baseline with tree-based models to determine whether non-linear decision boundaries improve churn F1-score and overall predictive performance.

---

# Conclusion

This project represents my practical implementation of a complete machine learning classification workflow using Logistic Regression.

The final model achieved **75% accuracy**, with a **0.61 F1-score** and **0.77 recall for the churn class**.

Although the final performance was moderate rather than exceptional, the project provided valuable hands-on experience with:

```text
Data Cleaning
      ↓
Categorical Encoding
      ↓
Feature Scaling
      ↓
Logistic Regression
      ↓
Class Imbalance Handling
      ↓
Regularization
      ↓
Hyperparameter Tuning
      ↓
Cross-Validation
      ↓
Model Evaluation
      ↓
Threshold Analysis
      ↓
Model Persistence
```

The most important takeaway from this project was that building a machine learning solution is an iterative process.

A project does not need to produce a perfect score to be valuable.

Understanding the data, identifying limitations, selecting appropriate evaluation metrics, analyzing model behavior, and understanding why a model performs the way it does are equally important parts of machine learning.

This project helped strengthen my understanding of the practical side of machine learning and provided a foundation for experimenting with more advanced classification algorithms in future projects.

---

## Author

**Siddharth**

B.Tech Artificial Intelligence & Data Science

Machine Learning | Artificial Intelligence | Data Science
