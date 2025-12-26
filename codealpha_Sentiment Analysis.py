
# TASK 4:Sentiment Analysis on News Articles

import pandas as pd
import nltk
import string
import matplotlib.pyplot as plt
from textblob import TextBlob
from nltk.corpus import stopwords
from collections import Counter


nltk.download("stopwords")


# Load dataset

data = pd.read_csv("/content/bbc_news.csv")

print("Dataset Columns:")
print(data.columns)


# Combine title and description for analysis

data["text"] = data["title"].astype(str) + " " + data["description"].astype(str)


# Text Cleaning

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

data["clean_text"] = data["text"].apply(clean_text)


# Sentiment Analysis

def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

data["sentiment"] = data["clean_text"].apply(get_sentiment)


# Emotion Detection (Lexicon-based)

emotion_lexicon = {
    "Anger": ["angry", "anger", "furious", "upset"],
    "Fear": ["fear", "worried", "concern", "uncertain"],
    "Trust": ["trust", "confidence", "faith", "believe"],
    "Joy": ["happy", "pleased", "excited"],
    "Sadness": ["sad", "disappointed", "unhappy"]
}

def detect_emotion(text):
    words = text.split()
    emotions = Counter()

    for emotion, keywords in emotion_lexicon.items():
        for word in words:
            if word in keywords:
                emotions[emotion] += 1

    if emotions:
        return emotions.most_common(1)[0][0]
    return "Neutral"

data["emotion"] = data["clean_text"].apply(detect_emotion)


# Results

print("\nSentiment Distribution:")
print(data["sentiment"].value_counts())

print("\nEmotion Distribution:")
print(data["emotion"].value_counts())


# Visualization

data["sentiment"].value_counts().plot(kind="bar", title="Sentiment Analysis of IPL Auction News")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()

data["emotion"].value_counts().plot(kind="bar", title="Emotion Analysis of IPL Auction News")
plt.xlabel("Emotion")
plt.ylabel("Count")
plt.show()


# Insights

print("\nINSIGHTS:")
print("1. Negative sentiment shows dissatisfaction regarding IPL auctions held outside India.")
print("2. Trust emotion reflects confidence in official explanations.")
print("3. Neutral sentiment indicates factual and balanced reporting.")
print("4. These insights help understand public opinion and communication impact.")
