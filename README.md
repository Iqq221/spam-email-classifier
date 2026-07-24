# 📧 Spam Email & SMS Classifier

An end-to-end Machine Learning web application built in Python that detects whether an incoming message or email is **Spam** or **Safe (Ham)** using Natural Language Processing (NLP) and Naive Bayes classification.

---

## 📌 Project Overview

This project trains a Machine Learning model on labeled email/text data to recognize patterns commonly found in spam or phishing attempts (such as urgent calls to action, promotional claims, and suspicious keywords). It features a clean, responsive web interface built with Streamlit.

### Key Features
* **Machine Learning Pipeline:** Uses `TfidfVectorizer` for text feature extraction and `MultinomialNB` (Naive Bayes) for text classification.
* **Model Persistence:** Freezes and saves trained models using `joblib` so predictions run instantaneously without retraining.
* **Interactive Web Interface:** Streamlit UI allowing users to paste custom messages and receive instant visual alerts (Safe vs. Spam).
* **Robust Encoding Support:** Built-in handling for non-standard CSV character encodings (`latin1`).

---

## 📁 Project Structure

```text
├── spam.csv            # The dataset used for training
├── train_model.py      # Script to preprocess data, train the model, and export assets
├── app.py              # Streamlit web app interface
├── spam_model.pkl      # Saved Naive Bayes trained model (generated after training)
├── vectorizer.pkl      # Saved TF-IDF vectorizer mapping (generated after training)
└── README.md           # Project documentation