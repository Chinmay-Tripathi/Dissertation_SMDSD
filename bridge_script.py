# bridge_script.py - Connects all pipeline components
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def create_meta_features(df):
    """Create meta features from text data"""
    meta_features = pd.DataFrame()
    
    # Text length features
    meta_features['text_length'] = df['text'].str.len()
    meta_features['word_count'] = df['text'].str.split().str.len()
    meta_features['sentence_count'] = df['text'].str.count(r'[.!?]+') + 1
    
    # Punctuation features
    meta_features['exclamation_count'] = df['text'].str.count('!')
    meta_features['question_count'] = df['text'].str.count(r'\?')
    meta_features['uppercase_ratio'] = df['text'].apply(lambda x: sum(c.isupper() for c in x) / max(len(x), 1))
    
    # Readability features (simplified)
    meta_features['avg_word_length'] = meta_features['text_length'] / meta_features['word_count']
    meta_features['avg_sentence_length'] = meta_features['word_count'] / meta_features['sentence_count']
    
    return meta_features.fillna(0)

def load_and_prepare_data():
    """Load processed data and create all required variables"""
    
    # Load preprocessed data (from preprocessing.py output)
    print("Loading preprocessed data...")
    train_df = pd.read_csv("preprocessed_train.csv")
    dev_df = pd.read_csv("preprocessed_dev.csv")
    
    # Load sentiment features (from sentiment_generation.py output)
    print("Loading sentiment features...")
    sentiment_df = pd.read_csv("emotion_analysis_results_d2.csv")
    
    # Split sentiment data back into train/dev based on original sizes
    train_size = len(train_df)
    train_sentiment = sentiment_df.iloc[:train_size]
    dev_sentiment = sentiment_df.iloc[train_size:]
    
    # Create meta features
    print("Creating meta features...")
    meta_features_train = create_meta_features(train_df)
    meta_features_dev = create_meta_features(dev_df)
    
    # Normalize meta features
    scaler = StandardScaler()
    meta_features_train = scaler.fit_transform(meta_features_train)
    meta_features_dev = scaler.transform(meta_features_dev)
    
    # Extract sentiment feature columns (14 dimensions)
    sentiment_cols = ['sentiment_score', 'positive', 'negative', 'neutral',
                     'joy', 'sadness', 'anger', 'fear', 'disgust', 'surprise', 
                     'trust', 'anticipation', 'emotional_intensity', 'emotional_complexity']
    
    train_sentiment_features = train_sentiment[sentiment_cols].fillna(0)
    dev_sentiment_features = dev_sentiment[sentiment_cols].fillna(0)
    
    # Labels
    y_train = train_df['label_encoded'].values
    y_dev = dev_df['label_encoded'].values
    
    return {
        'train_df': train_df,
        'dev_df': dev_df,
        'train_sentiment': train_sentiment_features,
        'dev_sentiment': dev_sentiment_features,
        'meta_features_train': meta_features_train,
        'meta_features_dev': meta_features_dev,
        'y_train': y_train,
        'y_dev': y_dev
    }

if __name__ == "__main__":
    # This bridge script would be called after preprocessing and sentiment generation
    data = load_and_prepare_data()
    
    # Save prepared data for use in other scripts
    np.save('train_sentiment.npy', data['train_sentiment'].values)
    np.save('dev_sentiment.npy', data['dev_sentiment'].values)
    np.save('meta_features_train.npy', data['meta_features_train'])
    np.save('meta_features_dev.npy', data['meta_features_dev'])
    np.save('y_train.npy', data['y_train'])
    np.save('y_dev.npy', data['y_dev'])
    
    print("✅ Data preparation complete! Saved numpy arrays for downstream processing.")