Fake News Detection using Naive Bayes

A machine learning project that classifies news articles as fake or not fake, using a Multinomial Naive Bayes model on word counts.

Overview

The model reads the text of a news article, converts it into word counts with CountVectorizer, and predicts a label with MultinomialNB.

Label	Meaning
0	Not fake
1	Fake
Results
Metric	Score
Train accuracy	93.51%
Test accuracy	90.02%
Dataset
File: train_news.csv
Size: 20,800 news articles
Columns: Unnamed: 0, id, headline, written_by, news, label
Input feature: news (article text)
Target: label
Some rows have missing text, so missing values in news are filled with an empty string before vectorizing.
How It Works
Load data: read train_news.csv with Pandas.
Split: 75% training and 25% testing (test_size=0.25, random_state=300).
Vectorize: turn text into word counts with CountVectorizer.
Train: fit a MultinomialNB model on the training counts.
Evaluate: print train and test scores.
Predict: classify new text, for example a news report pasted into the notebook.
Example Prediction
python
text = "Your news article text here"

input = cv.transform([text])
prediction = nb_model.predict(input)[0]

print("Prediction Label:", prediction)
print("Is this news fake?:", bool(prediction))

A Reuters report on a coal mine rescue in India was tested this way and returned label 0 (not fake).

Tech Stack
Python
Pandas
NumPy
Scikit-learn
Matplotlib
Seaborn
Google Colab
How to Run
Open fake_news_2.ipynb in Google Colab or Jupyter Notebook.
Place train_news.csv where you can reach it and update the path in the pd.read_csv(...) line. The notebook currently reads it from Google Drive.
Run all cells from top to bottom.

Install the libraries if needed:

bash
pip install pandas numpy scikit-learn matplotlib seaborn
Possible Improvements
Clean the text (lowercase, remove punctuation and stop words)
Try TfidfVectorizer instead of CountVectorizer
Add a confusion matrix, precision, recall and F1 score
Compare with other models such as Logistic Regression
Author

Muhammed Ihsan K Computer Science student, Bachelor's in Multimedia and Web Technology Nilgiri College of Arts and Science
