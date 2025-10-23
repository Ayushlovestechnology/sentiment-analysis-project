import pandas as pd

# Load Twitter Sentiment140 CSV
# Adjust filename as needed
file_path = 'data/training.1600000.processed.noemoticon.csv'
# Columns are unnamed, so specify:
col_names = ['target', 'ids', 'date', 'flag', 'user', 'text']
data = pd.read_csv(file_path, encoding='latin-1', names=col_names)

# Show first 5 rows
print(data.head())

# Check data info
print(data.info())

# Check missing values
print(data.isnull().sum())

import re
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

def clean_tweet(tweet):
    tweet = tweet.lower()
    tweet = re.sub(r'http\S+', '', tweet)       # Remove URLs
    tweet = re.sub(r'[^a-z\s]', '', tweet)      # Remove punctuation and numbers
    words = tweet.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

data['clean_text'] = data['text'].apply(clean_tweet)
# Print a few cleaned examples
print(data[['text','clean_text']].head())

from textblob import TextBlob

def get_sentiment(text):
    return TextBlob(text).sentiment.polarity  # Range: -1 (negative) to +1 (positive)

data['tb_score'] = data['clean_text'].apply(get_sentiment)
print(data[['clean_text','tb_score','target']].head())

import matplotlib.pyplot as plt

plt.figure(figsize=(8,4))
plt.hist(data['tb_score'], bins=50, color='skyblue', edgecolor='black')
plt.title('Distribution of TextBlob Sentiment Scores')
plt.xlabel('Sentiment score')
plt.ylabel('Number of tweets')
plt.tight_layout()
import os

# Define the directory path
output_dir = 'outputs'

# Check if the directory exists, and create it if it doesn't
if not os.path.exists(output_dir):
    # os.makedirs() creates all necessary intermediate directories
    os.makedirs(output_dir)

# The rest of your code can now save the file:
plt.savefig(os.path.join(output_dir, 'sentiment_distribution.png'))
plt.savefig('outputs/sentiment_distribution.png')
plt.show()

# Pie chart of label distribution
labels = ['Negative','Positive']
lbl_counts = [ (data['target']==0).sum(), (data['target']==4).sum() ]
plt.figure(figsize=(5,5))
plt.pie(lbl_counts, labels=labels, autopct='%1.1f%%', colors=['tomato','lightgreen'])
plt.title('Original Sentiment Label Distribution')
plt.savefig('outputs/label_distribution.png')
plt.show()
