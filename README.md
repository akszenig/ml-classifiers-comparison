# Machine Learning Classifiers Comparison

## Overview
This project explores and compares the performance of multiple machine learning classification algorithms using Python and the `scikit-learn` library. It includes both a custom algorithm implementation from scratch and the application of established models to classify generated datasets.

## Key Features & Models
* **Data Generation:** Utilizes `make_moons` to generate datasets (with noise injection) and splits them into training and test sets.
* **Custom Logistic Regression:** A built-from-scratch implementation of a logistic regression classifier, including a custom method for calculating class membership probabilities, explicitly avoiding built-in library solutions.
* **Decision Trees & Random Forests:** Compares different splitting criteria (Entropy vs. Gini) and analyzes the impact of tree depth and the number of estimators on overall model performance.
* **Support Vector Machine (SVM):** Implements and trains a robust SVM classifier.
* **Ensemble Learning:** Combines the SVM, Logistic Regression, and Random Forest models into a single, highly accurate `VotingClassifier`.

## Evaluation
The models are evaluated and compared using accuracy metrics. The results are analyzed to understand the trade-offs and strengths of each approach, supported by decision boundary visualizations.

## Technologies Used
* Python
* scikit-learn