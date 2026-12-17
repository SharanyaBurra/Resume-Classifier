# Resume Classifier | NLP & Machine Learning

## Project Overview
An academic machine learning project exploring binary classification of resume text into the dataset's Flagged and Unflagged labels. The notebook demonstrates data cleaning, exploratory analysis, text feature engineering, model comparison, and PDF-based inference.

## Dataset
- Input: `Updated_Resume_with_Class.csv`
- Original records: 3,446
- Records after cleaning: 2,458
- Occupational categories: 24
- Target: Unflagged (0), Flagged (1)

The notebook retrieves the dataset through Google Drive. Dataset access, provenance, label validity, and redistribution permissions have not been independently verified.

## Tools & Technologies
Python, Pandas, NumPy, scikit-learn, imbalanced-learn, Matplotlib, Seaborn, WordCloud, Joblib, PyPDF2, Google Colab.

## Methodology
1. Remove sparse and constant columns, handle missing values, and encode target labels.
2. Explore class and occupational category distributions using charts and word clouds.
3. Convert resume text into TF-IDF features (up to 5,000 features).
4. Explore SMOTE and random undersampling; the recorded balanced dataset contains 1,511 examples per class.
5. Train Multinomial Naive Bayes and Random Forest classifiers.
6. Compare classification reports, confusion matrices, and training/test metrics.
7. Save the Random Forest model and vectorizer and demonstrate predictions on uploaded PDF resumes.

## Recorded Experimental Results

| Metric | Naive Bayes | Random Forest |
|---|---:|---:|
| Test accuracy | 62% | 82% |
| Precision (Flagged) | 65% | 84% |
| Recall (Flagged) | 44% | 77% |
| F1-score (Flagged) | 52% | 80% |

These are historical notebook outputs, not independently validated performance estimates.

## Limitations & Future Improvements
- TF-IDF fitting and SMOTE occur before the final train/test split, creating data leakage risk. Future evaluation should split the original data first, fit TF-IDF on training data only, and apply resampling only to training folds.
- Random Forest achieves 100% training accuracy in the recorded experiment, suggesting possible overfitting.
- PDF flagging reasons are separate keyword-based heuristics, not explanations of the model's predictions.
- Label quality, fairness, privacy, and performance on unseen real-world resumes require further evaluation. This educational prototype is not intended for automated hiring decisions.

## How to Run
1. Open [the notebook](https://github.com/SharanyaBurra/Resume-Classifier/blob/main/Updated_COMP542_Project.ipynb) in [Google Colab](https://colab.research.google.com/github/SharanyaBurra/Resume-Classifier/blob/main/Updated_COMP542_Project.ipynb).
2. Obtain authorized access to the dataset and ensure the CSV is available at the notebook's expected path.
3. Install missing dependencies as needed and run the cells sequentially.
4. After training, use the PDF upload cell to explore predictions with a non-sensitive sample resume.

## Project Files
- `Updated_COMP542_Project.ipynb` — Data preparation, EDA, modeling, evaluation, and PDF inference.
- `LICENSE` — Repository license.

## Skills Demonstrated
Data cleaning, exploratory data analysis, natural language processing, TF-IDF, class imbalance handling, classification, model evaluation, and Python-based data visualization.
