SMS Spam Classifier

A machine learning model that classifies SMS/text messages as spam or ham (not spam). Built as my first end-to-end ML project while learning the full workflow — from raw data to a working, testable model.

What it does

Given a text message, the model predicts whether it's spam or a normal message. You can paste in your own messages and see it classify them in real time.

How it works

The project walks through a complete ML pipeline:

Load & clean — read the raw CSV, keep the relevant columns, rename them.
Explore — check the class balance (the data is imbalanced: ~87% ham, ~13% spam).
Preprocess — convert labels to numbers and split into training and test sets.
Vectorize text — turn messages into numbers using TF-IDF, which weights words by how informative they are.
Train — fit a Multinomial Naive Bayes classifier, a model well suited to word-frequency data.
Evaluate — measure performance with accuracy, a confusion matrix, and precision/recall/F1 (not just accuracy, since the data is imbalanced).
Predict — test the model on custom messages.
Key learnings
Data leakage: fit the TF-IDF vectorizer on the training data only, then transform both sets — fitting on the test set would leak information and inflate the score.
Accuracy can mislead: on imbalanced data, always guessing "ham" already scores ~87%, so accuracy alone is a poor measure. Precision, recall, and F1 for the spam class tell the real story.
Tech stack
Python
pandas — data handling
scikit-learn — TF-IDF vectorizer, Naive Bayes model, evaluation metrics
Google Colab — development environment
Dataset

SMS Spam Collection Dataset — ~5,500 labelled messages.

Kaggle: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
Original source: UCI Machine Learning Repository

The dataset (spam.csv) is not included in this repo — download it from the link above and place it alongside the notebook before running.

How to run
Open spam-classifier.ipynb in Google Colab (or Jupyter).
Download spam.csv from the dataset link above and upload it to the session.
Run the cells top to bottom.
