# Heart Disease Prediction (UCI Cleveland)

**University:** Üsküdar University  
**Course:** SE309 – AI and Data Science for Innovation in Health Science  
**Academic Year:** 2026–2027  
**Topic Code:** SE309-02  
**Project Type:** Individual  

## 1. Student Information

| Full Name | Student Number | GitHub Username |
|---|---|---|
| Leoncio Nsue Nkili Asangono | 220201902 | leoncionsuen12-arch |

## 2. Project Overview

This project investigates how machine learning algorithms can classify the presence or absence of heart disease using clinical measurements from the UCI Cleveland Heart Disease dataset.

The main research question is:

**How accurately can logistic regression and a decision tree identify records with heart disease, and which clinical variables contribute most to their predictions?**

The project compares two machine learning classifiers against a majority-class baseline. Their performance is evaluated using accuracy, sensitivity, specificity, confusion matrices, and five-fold cross-validation.

The project also examines classification errors and feature importance to understand the strengths and limitations of the models.

## 3. Dataset Description

The dataset was obtained from the UCI Machine Learning Repository.

| Property | Description |
|---|---|
| Dataset | Cleveland Heart Disease |
| Source | UCI Machine Learning Repository |
| Total records | 303 |
| Original input variables | 13 |
| Selected input variables | 11 |
| Target variable | num |
| Records with heart disease | 139 |
| Records without heart disease | 164 |
| License | CC BY 4.0 |

Dataset source:

https://archive.ics.uci.edu/dataset/45/heart+disease

Dataset DOI:

https://doi.org/10.24432/C52P4X

The dataset contains historical clinical records from Cleveland, United States. Its limited size and geographical coverage restrict the generalization of the findings.

The complete eight-question data note is available in Section 2 of the notebook.

## 4. Selected Features

The following eleven variables were used to train the models.

| Variable | Description |
|---|---|
| age | Age in years |
| sex | Recorded sex |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol |
| fbs | Fasting blood sugar above 120 mg/dL |
| restecg | Resting electrocardiographic results |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | Exercise-induced ST depression relative to rest |
| slope | Slope of the peak exercise ST segment |

The original target variable was converted into a binary classification problem.

| Original value | New value | Meaning |
|---|---|---|
| 0 | 0 | Absence of heart disease |
| 1, 2, 3, 4 | 1 | Presence of heart disease |

## 5. Exploratory Data Analysis

The exploratory analysis included:

- Distribution of positive and negative cases.
- Identification of missing values.
- Five-number statistical summaries.
- Detection of potentially impossible measurements.
- Age distribution by heart disease status.
- Maximum heart rate distribution by heart disease status.

The analysis identified four missing values in `ca` and two missing values in `thal`.

The age and maximum heart rate distributions showed considerable overlap between the two groups. This indicates that individual measurements alone do not completely separate the two classes.

## 6. Data Preparation

Two variables, `ca` and `thal`, were excluded because they require additional clinical testing. These variables also contained all the missing values in the dataset.

All 303 records were retained.

The dataset was divided using stratified sampling with a fixed random seed of 42.

| Dataset | Percentage | Records |
|---|---:|---:|
| Training set | Approximately 75% | 227 |
| Test set | Approximately 25% | 76 |
| Total | 100% | 303 |

Numerical variables were standardized using StandardScaler, while categorical variables were transformed using OneHotEncoder.

Preprocessing was implemented through scikit-learn pipelines. The preprocessing parameters were fitted exclusively on training data to prevent information leakage.

## 7. Machine Learning Models

### 7.1 Majority-Class Baseline

The baseline always predicts the most frequent class in the training dataset. It provides a reference for measuring whether the machine learning models improve classification performance.

### 7.2 Logistic Regression

Logistic regression estimates the probability that a record belongs to the positive class.

The maximum number of iterations was set to 1000 to allow the optimization algorithm to converge.

### 7.3 Decision Tree

The decision tree classifies records using a sequence of decision rules based on input variables.

The maximum depth was limited to three to maintain interpretability and reduce model complexity.

## 8. Evaluation Metrics

Three main evaluation metrics were used.

| Metric | Formula | Meaning |
|---|---|---|
| Accuracy | (TP + TN) / (TP + TN + FP + FN) | Proportion of correct predictions |
| Sensitivity | TP / (TP + FN) | Proportion of correctly identified positive cases |
| Specificity | TN / (TN + FP) | Proportion of correctly identified negative cases |

Where:

- TP = True Positive
- TN = True Negative
- FP = False Positive
- FN = False Negative

Sensitivity and specificity provide additional information about the types of errors produced by each classifier.

## 9. Experimental Results

All three models were evaluated using the same 76 test records.

| Model | Accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|
| Majority Baseline | 53.9% | 0.0% | 100.0% |
| Logistic Regression | 88.2% | 88.6% | 87.8% |
| Decision Tree | 78.9% | 80.0% | 78.0% |

Logistic regression achieved the highest test accuracy and correctly classified 67 out of 76 records.

The decision tree correctly classified 60 records.

The majority baseline achieved 53.9% accuracy despite missing every positive case. This demonstrates the importance of evaluating sensitivity and specificity alongside accuracy.

## 10. Confusion Matrix Analysis

The test dataset contained 35 positive cases and 41 negative cases.

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Majority Baseline | 41 | 0 | 35 | 0 |
| Logistic Regression | 36 | 5 | 4 | 31 |
| Decision Tree | 32 | 9 | 7 | 28 |

Logistic regression produced fewer false positives and false negatives than the decision tree.

Reducing false negatives is important when attempting to minimize missed cases. Reducing false positives can also help avoid unnecessary additional examinations.

## 11. Five-Fold Cross-Validation

Stratified five-fold cross-validation was performed using the 227 training records.

Each model was trained and evaluated across five folds, preserving approximately the same class distribution in each fold.

The following results represent the mean and sample standard deviation across the five folds.

| Model | Accuracy (%) | Sensitivity (%) | Specificity (%) |
|---|---:|---:|---:|
| Majority Baseline | 54.18 ± 0.92 | 0.00 ± 0.00 | 100.00 ± 0.00 |
| Logistic Regression | 75.76 ± 2.83 | 72.29 ± 13.48 | 79.00 ± 10.18 |
| Decision Tree | 69.19 ± 6.47 | 72.24 ± 10.10 | 66.77 ± 9.82 |

Logistic regression achieved the highest average accuracy and showed less variation in accuracy than the decision tree.

Both trained classifiers achieved similar average sensitivity. Logistic regression achieved higher average specificity.

The difference between the test accuracy of 88.2% and the cross-validation accuracy of 75.76% suggests that the original test split may have been particularly favorable. The smaller training samples used within each fold may also have influenced performance.

## 12. Feature Importance

Permutation feature importance was applied to the logistic regression model using balanced accuracy as the scoring metric.

Each feature was randomly shuffled 30 times to measure its contribution to predictive performance.

| Rank | Feature | Average decrease in balanced accuracy (percentage points) |
|---|---|---:|
| 1 | Chest pain type (cp) | 11.96 |
| 2 | ST depression (oldpeak) | 9.81 |
| 3 | Recorded sex (sex) | 8.51 |
| 4 | Maximum heart rate (thalach) | 6.33 |
| 5 | Resting blood pressure (trestbps) | 5.90 |

Chest pain type had the strongest influence on the fitted model's predictions according to this analysis.

Feature importance measures predictive contribution and does not establish a causal relationship between a variable and heart disease.

## 13. Error Analysis

Logistic regression incorrectly classified nine test records.

| Error Type | Number of Records |
|---|---:|
| False Positives | 5 |
| False Negatives | 4 |
| Total Errors | 9 |

The average measurements of the incorrectly classified records were examined.

| Measurement | False Negatives | False Positives |
|---|---:|---:|
| Age (years) | 48.75 | 63.40 |
| Cholesterol (mg/dL) | 219.00 | 235.60 |
| Maximum heart rate (bpm) | 164.25 | 151.20 |
| Oldpeak | 2.40 | 0.94 |

The false-negative group had a lower average age and a higher average maximum heart rate than the false-positive group.

The small number of incorrectly classified records limits the conclusions that can be drawn from these differences.

## 14. Limitations and Possible Harms

The main limitations of this project include:

- A relatively small dataset of 303 records.
- Historical data from a single cohort.
- Limited geographical and population diversity.
- Variation in performance across cross-validation folds.
- Binary classification that combines the original positive target categories.
- Absence of external validation using an independent dataset.

False-negative predictions could provide false reassurance and delay further evaluation. False-positive predictions could cause anxiety and unnecessary examinations.

This project is intended for academic purposes. Further research and independent validation would be required before considering any clinical application.

## 15. Conclusion

Logistic regression achieved the best overall performance among the evaluated models, with a test accuracy of 88.2%, sensitivity of 88.6%, and specificity of 87.8%.

It also achieved the highest average accuracy during five-fold cross-validation.

Chest pain type, exercise-induced ST depression, and recorded sex were the most influential features according to permutation importance.

The difference between test and cross-validation performance highlights the importance of evaluating models across multiple data partitions.

Future research could investigate larger datasets, external validation, subgroup performance, and additional classification techniques.

## 16. How to Run the Project

The project was developed using Python in Google Colab.

1. Open [project.ipynb](notebooks/project.ipynb).
2. Select **Open in Colab**.
3. Connect to a Python runtime.
4. Select **Runtime → Run all**.
5. Wait until all cells finish executing.

The notebook automatically downloads the dataset from the UCI Machine Learning Repository.

An internet connection is required. The project uses a standard CPU runtime.

## 17. Repository Structure

| File | Description |
|---|---|
| README.md | Project report, methodology, results, and execution instructions |
| notebooks/project.ipynb | Complete Python implementation, visualizations, and experimental results |
| interim_report.pdf | Earlier project progress report |

## 18. Individual Contributions

**Leoncio Nsue Nkili Asangono — 220201902**

This project was completed individually.

My responsibilities included:

- Organizing and executing the Google Colab notebook.
- Exploring the dataset and reviewing missing values.
- Preparing training and testing datasets.
- Training and comparing classification models.
- Evaluating accuracy, sensitivity, and specificity.
- Reviewing confusion matrices.
- Performing five-fold cross-validation.
- Examining permutation feature importance.
- Analyzing incorrectly classified records.
- Generating and reviewing visualizations.
- Verifying numerical results against notebook outputs.
- Maintaining the GitHub repository and project documentation.

## 19. Libraries and AI Tools

| Tool | Purpose |
|---|---|
| Python | Programming language |
| Google Colab | Development and execution environment |
| pandas | Data manipulation and statistical analysis |
| Matplotlib | Charts and visualizations |
| scikit-learn | Preprocessing, model training, and evaluation |
| GitHub | Version control and documentation |
| ChatGPT | Assistance with developing, improving documentation, and interpreting experimental results |

All reported numerical results were checked against the outputs generated in Google Colab.

## 20. References

1. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

2. [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)

3. [Scikit-learn Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

4. [Scikit-learn Decision Tree Classifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)

5. [Scikit-learn Cross-Validation](https://scikit-learn.org/stable/modules/cross_validation.html)

6. [Scikit-learn Permutation Importance](https://scikit-learn.org/stable/modules/permutation_importance.html)

7. [Scikit-learn Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)

8. [Pandas Documentation](https://pandas.pydata.org/docs/)

9. [Matplotlib Documentation](https://matplotlib.org/stable/)
