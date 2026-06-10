import joblib
import numpy as np

MODEL_PATH = r"C:\Users\shukl\OneDrive\Desktop\Email_spam\models\svm_model.pkl"
VEC_PATH = r"C:\Users\shukl\OneDrive\Desktop\Email_spam\models\svm_tfidf.pkl"

model = joblib.load(MODEL_PATH)
tfidf = joblib.load(VEC_PATH)

feature_names = np.array(tfidf.get_feature_names_out())
weights = model.coef_[0]

top_n = 20

top_spam_idx = np.argsort(weights)[-top_n:][::-1]
top_ham_idx = np.argsort(weights)[:top_n]

print("\nTOP SPAM WORDS / PHRASES\n")
for i in top_spam_idx:
    print(f"{feature_names[i]:<30}  {weights[i]:.4f}")

print("\nTOP HAM WORDS / PHRASES\n")
for i in top_ham_idx:
    print(f"{feature_names[i]:<30}  {weights[i]:.4f}")
