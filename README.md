# NLP Sentiment Analysis

A machine learning-based NLP project that classifies customer reviews into **Positive, Neutral, and Negative** sentiment categories.

## Project Overview

This project implements a complete sentiment analysis workflow, including text preprocessing, feature extraction, model training, model comparison, hyperparameter tuning, and deployment using Streamlit.

## Dataset

* **Records:** 1,440 customer reviews
* **Target:** Sentiment
* **Classes:** Positive, Neutral, Negative

## Technologies Used

* Python
* Pandas
* NumPy
* NLTK
* Scikit-learn
* TF-IDF
* GridSearchCV
* Streamlit
* Joblib

## Machine Learning Models

The following classification models were evaluated:

* Multinomial Naive Bayes
* Logistic Regression
* Linear SVM
* Random Forest

## NLP & Preprocessing

* Text cleaning
* Lowercasing
* Stop-word removal
* Lemmatization
* N-gram analysis
* TF-IDF feature extraction
* Feature engineering

## Model Evaluation

Models were evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix
* Classification Report

The Linear SVM achieved a **77.08% test accuracy** and **75.00% weighted F1-score** after hyperparameter tuning using GridSearchCV with 5-fold cross-validation.

## Deployment

The trained model and TF-IDF vectorizer were saved using Joblib and integrated into a Streamlit application for interactive sentiment prediction.

### Live Demo

[Open Sentiment Analysis App](https://nlp-sentiment-analysis-zvtdbqph9oheyvrzdswg8y.streamlit.app/)

### GitHub Repository

[View Source Code](https://github.com/vemireddynarasimhareddy115-coder/NLP-Sentiment-Analysis)

## Project Structure

```text
NLP-Sentiment-Analysis/
│
├── app.py
├── NLP sentiment analysis.ipynb
├── best_sentiment_model.pkl
├── tfidf_vectorizer.pkl
├── sample_reviews.csv
├── requirements.txt
└── README.md
```

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/vemireddynarasimhareddy115-coder/NLP-Sentiment-Analysis.git
cd NLP-Sentiment-Analysis
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## Key Skills Demonstrated

**NLP | Machine Learning | Text Classification | TF-IDF | Model Evaluation | Hyperparameter Tuning | GridSearchCV | Python | Scikit-learn | Streamlit**
