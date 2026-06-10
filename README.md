<<<<<<< HEAD
# Email Spam Classification using NLP and Machine Learning

## Overview

This project is a learning-focused implementation of an email spam classifier using classical Natural Language Processing (NLP) techniques and Machine Learning.

The goal was to understand the complete NLP pipeline, from raw email collection and preprocessing to feature extraction, model training, evaluation, prediction, and model interpretability.

---

## Dataset

Dataset Used: SpamAssassin Public Corpus

Dataset Statistics:

* Total Emails: 5,851
* Ham (Legitimate Emails): 3,952
* Spam Emails: 1,899

The dataset contains real-world emails including raw email content, headers, mailing list discussions, and spam messages.

---

## Project Pipeline

Raw Emails
→ Data Loading
→ Email Cleaning & Preprocessing
→ TF-IDF Feature Extraction
→ Model Training
→ Model Evaluation
→ Prediction System
→ Model Interpretation

---

## Preprocessing

The preprocessing pipeline includes:

1. Removal of email headers
2. Removal of HTML tags
3. Removal of URLs
4. Removal of numbers
5. Removal of special characters
6. Conversion to lowercase
7. Removal of extra whitespace
8. Stopword removal using NLTK

This helps reduce noise and improves the quality of features used for training.

---

## Feature Engineering

TF-IDF (Term Frequency - Inverse Document Frequency) was used to convert text into numerical features.

Configuration:

* Maximum Features: 5000
* N-grams: Unigrams and Bigrams
* Stopword Removal

TF-IDF gives higher importance to words that are informative and lower importance to frequently occurring words.

---

## Models Implemented

### 1. Multinomial Naive Bayes

Accuracy: 97.61%

This model served as a baseline classifier for comparison.

### 2. Linear Support Vector Machine (Linear SVM)

Accuracy: 99.49%

The Linear SVM significantly outperformed Naive Bayes and became the final model used in the project.

---

## Results

### Naive Bayes

Accuracy: 97.61%

Confusion Matrix:

[[785, 6],
[22, 358]]

### Linear SVM

Accuracy: 99.49%

Confusion Matrix:

[[789, 2],
[4, 376]]

The SVM model reduced false negatives and false positives while improving overall accuracy.

---

## Prediction System

A prediction pipeline was developed that:

* Cleans incoming email text
* Converts text into TF-IDF features
* Uses the trained model for classification
* Returns predicted email category

Threshold-based decision logic was also explored to classify emails as:

* Spam
* Promotional
* Review
* Ham

---

## Model Interpretability

To better understand model behavior, feature weights learned by the Linear SVM were analyzed.

Top spam indicators and ham indicators were extracted from the trained model to understand why specific emails were classified as spam or legitimate.

This helped identify dataset-specific patterns and improved understanding of model decisions.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* NLTK
* TF-IDF Vectorization
* Multinomial Naive Bayes
* Linear SVM
* Joblib

---

## Project Structure

Email_spam/

├── data/

├── models/

├── src/

│   ├── load_data.py

│   ├── preprocess.py

│   ├── make_clean_data.py

│   ├── train_model.py

│   ├── train_svm.py

│   ├── predict.py

│   └── inspect_svm.py

├── README.md

├── requirements.txt

└── .gitignore

---

## Key Learnings

* NLP preprocessing techniques
* TF-IDF feature engineering
* Naive Bayes classification
* Support Vector Machines
* Model evaluation using confusion matrices
* Feature importance analysis
* Threshold-based classification strategies
* Dataset bias and model interpretability

---

## Future Improvements

* Multi-class classification (Spam / Promotional / Ham)
* Hyperparameter tuning
* Deployment using Streamlit or Flask
* Training on larger and more diverse datasets
* Experimenting with deep learning approaches

---

## Author

Shubh Shukla

This project was built as part of my machine learning and NLP learning journey to gain practical experience with text classification systems.
