import joblib
import re
import math

MODEL_PATH = r"C:\Users\shukl\OneDrive\Desktop\Email_spam\models\svm_model.pkl"
VEC_PATH = r"C:\Users\shukl\OneDrive\Desktop\Email_spam\models\svm_tfidf.pkl"

model = joblib.load(MODEL_PATH)
tfidf = joblib.load(VEC_PATH)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def classify_with_threshold(score):
    if score >= 2.0:
        return "spam"
    elif score >= 0.5:
        return "promotional"
    elif score >= -0.5:
        return "review"
    else:
        return "ham"

def predict_email(text):
    cleaned = clean_text(text)
    vector = tfidf.transform([cleaned])

    score = model.decision_function(vector)[0]
    label = classify_with_threshold(score)

    confidence = sigmoid(abs(score))
    confidence = round(confidence, 4)

    return label, score, confidence

if __name__ == "__main__":
    sample = input("Enter email text to classify: ")
    label, score, confidence = predict_email(sample)

    print("\nPrediction:", label)
    print("Decision score:", round(score, 4))
    print("Confidence:", confidence)
