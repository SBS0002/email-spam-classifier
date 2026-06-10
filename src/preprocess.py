import re
import nltk
from nltk.corpus import stopwords

# Download stopwords if not already done
nltk.download('stopwords')

STOPWORDS = set(stopwords.words('english'))

def clean_email(text):
    # 1. Remove email headers (From:, Subject:, Received:, etc.)
    text = re.sub(r"^(From|To|Subject|Cc|Bcc|Date|Received|Return-Path|Delivered-To):.*\n?", "", text, flags=re.MULTILINE)

    # 2. Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # 3. Remove URLs
    text = re.sub(r"http\S+|www.\S+", " ", text)

    # 4. Remove numbers
    text = re.sub(r"\d+", " ", text)

    # 5. Remove non-alphabet characters
    text = re.sub(r"[^a-zA-Z]", " ", text)

    # 6. Lowercase
    text = text.lower()

    # 7. Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # 8. Remove stopwords
    words = [w for w in text.split() if w not in STOPWORDS]

    return " ".join(words)
