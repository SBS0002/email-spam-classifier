import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

DATA_PATH = r"C:\Users\shukl\OneDrive\Desktop\Email_spam\data\clean_emails.csv"
MODEL_PATH = r"C:\Users\shukl\OneDrive\Desktop\Email_spam\models\spam_model.pkl"
VEC_PATH = r"C:\Users\shukl\OneDrive\Desktop\Email_spam\models\tfidf_vectorizer.pkl"

df = pd.read_csv(DATA_PATH)
print("Loaded data shape:", df.shape)
print(df['label'].value_counts())

tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df['clean_text'])
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

joblib.dump(model, MODEL_PATH)
joblib.dump(tfidf, VEC_PATH)

print("\nModel and TF-IDF vectorizer saved successfully!")
