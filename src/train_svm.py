import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

DATA_PATH = r"C:\Users\shukl\OneDrive\Desktop\Email_spam\data\clean_emails.csv"
MODEL_PATH = r"C:\Users\shukl\OneDrive\Desktop\Email_spam\models\svm_model.pkl"
VEC_PATH = r"C:\Users\shukl\OneDrive\Desktop\Email_spam\models\svm_tfidf.pkl"

df = pd.read_csv(DATA_PATH)

X_text = df["clean_text"]
y = df["label"]

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X = tfidf.fit_transform(X_text)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = LinearSVC(C=1.0)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

joblib.dump(model, MODEL_PATH)
joblib.dump(tfidf, VEC_PATH)

print("\nLinear SVM model saved successfully!")
