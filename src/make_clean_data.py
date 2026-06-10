import pandas as pd
from preprocess import clean_email

INPUT_PATH = r"C:\Users\shukl\OneDrive\Desktop\Email_spam\data\emails.csv"
OUTPUT_PATH = r"C:\Users\shukl\OneDrive\Desktop\Email_spam\data\clean_emails.csv"

df = pd.read_csv(INPUT_PATH)

df['clean_text'] = df['text'].apply(clean_email)

print(df.head())

df.to_csv(OUTPUT_PATH, index=False)
print("Saved cleaned data to clean_emails.csv")
import pandas as pd

df = pd.read_csv(r"C:\Users\shukl\OneDrive\Desktop\Email_spam\data\clean_emails.csv")
print(df['label'].value_counts())
