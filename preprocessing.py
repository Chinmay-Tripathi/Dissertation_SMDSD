import pandas as pd
train_df = pd.read_csv("train_df_with_features.csv")
dev_df = pd.read_csv("dev_df_with_features.csv")

import pandas as pd
import re
import nltk
import emoji
from wordfreq import word_frequency
from nltk.tokenize import word_tokenize

# Download NLTK tokenizer resources
nltk.download("punkt")

# Reddit slang dictionary
REDDIT_SLANG = {
    "tbh": "to be honest",
    "idk": "i do not know",
    "imo": "in my opinion",
    "smh": "shaking my head",
    "ftw": "for the win",
    "fyi": "for your information",
    "btw": "by the way",
    "ikr": "i know right",
    "omg": "oh my god",
    "thx": "thanks",
    "u": "you",
    "r": "are",
    "y": "why",
    "cuz": "because",
}

# Step 1: Replace ' : [removed]' at the end with '.'
def replace_removed_pattern(df, name):
    # Match only posts that end with ' : [removed]'
    pattern = r" : \[removed\]$"
    mask = df['text'].str.contains(pattern, regex=True)
    original = df.loc[mask, 'text'].copy()
    # Replace ' : [removed]' with '.'
    cleaned = df.loc[mask, 'text'].str.replace(pattern, ".", regex=True).str.strip()
    result = pd.DataFrame({'Before': original, 'After': cleaned})
    #print(f"\n{name} posts ending with ' : [removed]':")
    #print(result.head(10))  # Show only first 10 modified posts
    df.loc[mask, 'text'] = cleaned

# ✅ Normalize text
def normalize_text(text):
    if not isinstance(text, str) or pd.isna(text):
        return ""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text

# ✅ Clean URLs, mentions, special chars
def clean_text(text):
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-zA-Z0-9.,!?;:'\"()\s]", "", text)
    return text.strip()

# ✅ Normalize elongated words
def normalize_elongated_words(text):
    return re.sub(r"(.)\1{2,}", r"\1\1", text)

# ✅ Expand slang
def expand_slang(text):
    words = text.split()
    words = [REDDIT_SLANG[word] if word in REDDIT_SLANG else word for word in words]
    return " ".join(words)

# ✅ Remove emojis from text
def convert_emojis(text):
    # Remove emojis using unicode ranges
    emoji_pattern = re.compile(
        "["
        u"\U0001F600-\U0001F64F"  # emoticons
        u"\U0001F300-\U0001F5FF"  # symbols & pictographs
        u"\U0001F680-\U0001F6FF"  # transport & map symbols
        u"\U0001F1E0-\U0001F1FF"  # flags
        u"\U00002500-\U00002BEF"  # Chinese characters
        u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE
    )
    return emoji_pattern.sub(r'', text)

# ✅ Full preprocessing pipeline
def preprocess_reddit_text(text):
    text = normalize_text(text)
    text = clean_text(text)
    text = normalize_elongated_words(text)
    text = expand_slang(text)
    text = convert_emojis(text)
    return text

# ✅ Drop missing values
train_df.dropna(subset=["text"], inplace=True)
dev_df.dropna(subset=["text"], inplace=True)

# ✅ Step 1: Replace ' : [removed]' at end of post
replace_removed_pattern(train_df, "Train")
replace_removed_pattern(dev_df, "Dev")

# ✅ Step 2: Preprocess all posts
train_df["text"] = train_df["text"].astype(str).apply(preprocess_reddit_text)
dev_df["text"] = dev_df["text"].astype(str).apply(preprocess_reddit_text)

# ✅ Remove very short posts
train_df = train_df[train_df["text"].str.len() >= 5]
dev_df = dev_df[dev_df["text"].str.len() >= 5]

train_df = train_df.drop_duplicates(subset="text")
dev_df = dev_df.drop_duplicates(subset="text")

# Label distribution after removing duplicates (TSV)
print("✅ Label distribution from train file:")
print(train_df['label'].value_counts())

# Label distribution after removing duplicates (TSV)
print("✅ Label distribution from dev file:")
print(dev_df['label'].value_counts())

print("✅ Preprocessing complete! Cleaned datasets saved.")

from sklearn.preprocessing import LabelEncoder

# Initialize the encoder
le = LabelEncoder()

# Fit on train 'new_label' and transform both train and dev
train_df['label_encoded'] = le.fit_transform(train_df['label'])
dev_df['label_encoded'] = le.transform(dev_df['label'])

# Optional: check mapping
label_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
print("Label Mapping:", label_mapping)
print(train_df.head())
print(dev_df.head())

# Save preprocessed data for next steps
train_df.to_csv('preprocessed_train.csv', index=False)
dev_df.to_csv('preprocessed_dev.csv', index=False)
print("✅ Preprocessed data saved!")
