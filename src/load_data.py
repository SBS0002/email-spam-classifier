import os
import pandas as pd

DATA_PATH = r"C:\Users\shukl\OneDrive\Desktop\Email_spam\data\raw"
OUTPUT_PATH = r"C:\Users\shukl\OneDrive\Desktop\Email_spam\data\emails.csv"


def load_emails_from_folder(folder_path, label):
    texts = []
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        # skip weird files
        if not os.path.isfile(file_path):
            continue

        try:
            with open(file_path, "r", encoding="latin-1") as f:
                content = f.read()
                texts.append(content)
        except:
            continue

    return pd.DataFrame({"text": texts, "label": label})


def load_all_data():
    datasets = []

    folders = {
        "easy_ham": "ham",
        "easy_ham_2": "ham",
        "spam": "spam",
        "spam_2": "spam"
    }

    for folder, label in folders.items():
        full_path = os.path.join(DATA_PATH, folder)
        print(f"Loading {folder} as {label}...")
        df = load_emails_from_folder(full_path, label)
        datasets.append(df)

    final_df = pd.concat(datasets).reset_index(drop=True)
    return final_df


if __name__ == "__main__":
    df = load_all_data()
    print(df.head())
    print(df['label'].value_counts())
    df.to_csv(OUTPUT_PATH, index=False)
    print("Saved cleaned dataset to data/emails.csv")
