# Social Media Sentiment Analysis Project

## Overview

This project performs sentiment analysis on a large dataset of social media posts (tweets) to classify the sentiment expressed as positive or negative. It leverages Python libraries such as Pandas for data processing and TextBlob for sentiment scoring.

---

## Dataset

The dataset used is the Sentiment140 dataset, containing 1.6 million labeled tweets.

Due to GitHub file size limits, the dataset is not included in this repository.

You can download the dataset from Google Drive here:  
[Download Dataset](https://drive.google.com/file/d/1AVT66KS8PsROgUNomdfz_0uTAD7tLh4L/view?usp=drive_link)

---

## Features

- Loading and inspecting a large dataset of tweets
- Cleaning tweet text by removing URLs, punctuation, and stopwords
- Applying TextBlob to calculate sentiment polarity scores
- Visualizing sentiment score distribution and label proportions
- Saving outputs and charts to the `outputs` folder for review

---

## Prerequisites

- Python 3.x
- Libraries:
  - pandas
  - matplotlib
  - seaborn
  - nltk
  - textblob

Install dependencies using pip:


---

## How to Run

1. Download the dataset from the Google Drive link above.
2. Extract and place the CSV file into the `data` folder:
3. Run the main Python script:


4. View output plots saved in the `outputs` directory.

---

## File Structure

sentiment-analysis/
│
├── data/ # Dataset CSV stored here (not pushed to repo)
│ └── training.1600000.processed.noemoticon.csv
│
├── outputs/ # Output visualizations and processed files
│ ├── sentiment_distribution.png
│ └── label_distribution.png
│
├── sentiment_analysis.py # Main script
├── README.md # This file
└── .gitignore # To ignore large dataset file

---

## Author

Ayush Kumar  
GitHub: [Ayushlovestechnology](https://github.com/Ayushlovestechnology)  
LinkedIn: [Ayush Kumar](https://www.linkedin.com/in/ayush-kumar-48145a274)

---
