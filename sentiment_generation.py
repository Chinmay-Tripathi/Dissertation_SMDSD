import pandas as pd
import time
import requests
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

# Configuration
API_KEY = "###################"  # API key
request_delay = 0.15  # Delay between requests to avoid rate limiting
max_workers = 8  # Number of concurrent threads

# Function to analyze sentiment and emotions in text
def analyze_text_emotions(text):
    # Add delay to avoid rate limiting
    time.sleep(request_delay)

    try:
        response = requests.post(
            "https://api.deepseek.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={
                "model": "deepseek-chat",
                "messages": [{
                    "role": "user",
                    "content": f"""Analyze the following text for both sentiment and specific emotions. Provide:

1. SENTIMENT: A sentiment score between -1.0 and 1.0
2. SENTIMENT PROBABILITIES: Values (0-1) for positive, negative, and neutral sentiment
3. CORE EMOTIONS: Values (0-1) for eight basic emotions
4. EMOTIONAL INTENSITY: Overall emotional intensity value (0-1)
5. EMOTIONAL COMPLEXITY: Number of distinct emotions detected above threshold (0.20)

SENTIMENT SCORING GUIDELINES:
- Extremely negative sentiment = -1.0
- Neutral sentiment = 0.0
- Extremely positive sentiment = 1.0
- Use precise decimals for nuanced sentiment (e.g., -0.3, 0.7)

EMOTION SCORING GUIDELINES:
- Each emotion score (0-1) represents its presence and intensity
- Multiple emotions can be present simultaneously
- Score emotions independently (they don't need to sum to 1)
- Score each emotion based on strength of evidence in text:
  * 0: Completely absent
  * 0.10-0.20: Barely detectable
  * 0.21-0.40: Mildly present
  * 0.41-0.60: Moderately present
  * 0.61-0.80: Strongly present
  * 0.81-0.100: Extremely dominant

EMOTIONAL INTENSITY GUIDELINES:
- Overall emotional intensity score (0-1) represents how emotional (vs. neutral/factual) the text is
- High scores for very emotional language regardless of specific emotion
- Low scores for factual, objective, or emotionally restrained text

EMOTIONAL COMPLEXITY GUIDELINES:
- Count of distinct emotions scoring above 0.20
- Range: 0 (no clear emotions) to 8 (all emotions present)

Text: {text[:1200]}

Respond ONLY with the numeric values in this exact format:
sentiment_score: [score]
positive: [probability]
negative: [probability]
neutral: [probability]
joy: [score]
sadness: [score]
anger: [score]
fear: [score]
disgust: [score]
surprise: [score]
trust: [score]
anticipation: [score]
emotional_intensity: [score]
emotional_complexity: [count]"""
                }],
                "max_tokens": 200,  # Increased to handle additional outputs
                "temperature": 0
            }
        )
        data = response.json()
        result = data["choices"][0]["message"]["content"].strip()

        # Parse the response to extract values
        try:
            lines = result.split('\n')
            analysis_data = {}

            for line in lines:
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip().lower()
                    value = value.strip()
                    try:
                        # Try removing square brackets if present
                        value = value.strip('[]')
                        value = float(value)
                    except ValueError:
                        return f"error: could not parse value '{value}' in line '{line}'"
                    analysis_data[key] = value

            # Ensure sentiment score is within bounds
            if 'sentiment_score' in analysis_data:
                analysis_data['sentiment_score'] = max(-1.0, min(1.0, analysis_data['sentiment_score']))

            return analysis_data
        except Exception as e:
            return f"error: could not parse result - {result} - {str(e)}"

    except Exception as e:
        return f"error: {str(e)}"

# Example usage with a DataFrame
def process_dataframe(df, text_column='text'):
    # Define all expected columns
    analysis_columns = [
        'sentiment_score', 'positive', 'negative', 'neutral',
        'joy', 'sadness', 'anger', 'fear', 'disgust', 'surprise', 'trust', 'anticipation',
        'emotional_intensity', 'emotional_complexity'
    ]

    # Add columns if not present
    for col in analysis_columns:
        if col not in df.columns:
            df[col] = None

    # Filter only unprocessed rows (using sentiment_score as indicator)
    to_analyze = df[df['sentiment_score'].isna()]

    total = len(to_analyze)
    print(f"Analyzing sentiment and emotions for {total} rows with {max_workers} threads...")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(analyze_text_emotions, row[text_column]): idx
            for idx, row in to_analyze.iterrows()
        }

        for i, future in enumerate(as_completed(futures), 1):
            idx = futures[future]
            try:
                result = future.result()
                if isinstance(result, dict):
                    for key, value in result.items():
                        if key in df.columns:
                            df.at[idx, key] = value
                else:
                    df.at[idx, 'error'] = result
            except Exception as e:
                df.at[idx, 'error'] = f"error: {str(e)}"

            sys.stdout.write(f"\rProgress: {i}/{total} ({(i/total)*100:.1f}%)")
            sys.stdout.flush()

    print("\nAnalysis complete!")
    return df

# For standalone use
def analyze_text_samples(text_list):
    results = []

    print(f"Analyzing {len(text_list)} samples...")

    for i, text in enumerate(text_list, 1):
        analysis_data = analyze_text_emotions(text)
        results.append(analysis_data)

        if isinstance(analysis_data, dict):
            print(f"Sample {i}:")

            # Sentiment scores
            print("  Sentiment:")
            print(f"    sentiment_score: {analysis_data.get('sentiment_score', 'N/A')}")
            print(f"    positive: {analysis_data.get('positive', 'N/A')}")
            print(f"    negative: {analysis_data.get('negative', 'N/A')}")
            print(f"    neutral: {analysis_data.get('neutral', 'N/A')}")

            # Core emotions
            print("  Emotions:")
            for emotion in ['joy', 'sadness', 'anger', 'fear', 'disgust', 'surprise', 'trust', 'anticipation']:
                print(f"    {emotion}: {analysis_data.get(emotion, 'N/A')}")

            # Emotional characteristics
            print("  Emotional Characteristics:")
            print(f"    emotional_intensity: {analysis_data.get('emotional_intensity', 'N/A')}")
            print(f"    emotional_complexity: {analysis_data.get('emotional_complexity', 'N/A')}")
            print()
        else:
            print(f"Sample {i}: {analysis_data}")
            print()

    return results

# Example usage
if __name__ == "__main__":
    # Option 1: Individual text samples
    '''sample_texts = [
        "I had the most amazing day ever! Everything went perfectly and I couldn't be happier!",
        "This product is terrible. I regret purchasing it and will never buy from this company again.",
        "The weather is cloudy today with a chance of rain in the afternoon.",
        "I'm feeling a bit down today, but I know things will get better soon.",
        "I can't believe how awful this situation is. I don't know how I'll ever recover from this disaster."
    ]

    #analyze_text_samples(sample_texts)

    # Option 2: Process DataFrame
    # Uncomment and modify as needed

    # Load your data
    # df = pd.read_csv('final_train_dev_combined.csv')'''


    train_df = pd.read_csv('preprocessed_train.csv')
    dev_df = pd.read_csv('preprocessed_dev.csv')
    combined_df = pd.concat([train_df, dev_df], ignore_index=True)
    df = process_dataframe(combined_df, text_column='text')
    df.to_csv('emotion_analysis_results_d2.csv', index=False)

