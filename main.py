import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob

print("Step 1")

data = pd.read_csv("../Dataset/amazon_reviews.csv")
print("Step 2")

print(data["Text"].head())

print("Step 3")

data = data.head(20)
data["Sentiment"] = data["Text"].apply(
    lambda x: TextBlob(str(x)).sentiment.polarity
)

print("Step 4")

print(data[["Text", "Sentiment"]].head())
data["Sentiment_Label"] = data["Sentiment"].apply(
    lambda x: "Positive" if x > 0 else ("Negative" if x < 0 else "Neutral")
)

print(data[["Text", "Sentiment", "Sentiment_Label"]].head())
print("\nSentiment Counts:")
print(data["Sentiment_Label"].value_counts())
counts = data["Sentiment_Label"].value_counts()

counts.plot(kind="bar")

plt.title("Sentiment Analysis of Amazon Reviews")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.savefig("Sentiment_Analysis.png")
plt.show()