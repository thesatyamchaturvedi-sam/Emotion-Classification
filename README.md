# Emotion AI

Emotion AI is a Streamlit dashboard that classifies text into Neutral, Anger, Fear, Joy, and Sadness using the supplied fitted TF-IDF vectorizer and Logistic Regression classifier. The model and vectorizer are loaded with Joblib from paths relative to `app.py`.

## Features

- Analyze up to 5,000 characters with a character counter, validation, loading feedback, and an emotion-specific result card.
- View the analyzed text, model name, UTC timestamp, and genuine class probabilities in horizontal bars and a Plotly donut.
- Review or clear the latest 50 predictions in the current session. The application does not persist text to a database.
- Learn how the model and text processing work on the About page.

## Technology and model

Python 3.12, NLP, TF-IDF, Logistic Regression, scikit-learn 1.6.1, Joblib, Streamlit, and Plotly. The fitted vectorizer represents text with 50,000 word unigram and bigram features. It lowercases input, uses the saved tokenizer pattern, applies smoothed IDF and sublinear term frequency, and normalizes vectors to unit L2 norm. No stop-word list or custom tokenizer is configured.

The app calls the saved vectorizer's `transform` method, then the saved model's `predict` method. It maps class IDs exactly as follows.

| ID | Emotion |
| --- | --- |
| 0 | Neutral |
| 1 | Anger |
| 2 | Fear |
| 3 | Joy |
| 4 | Sadness |

The reported experimental test accuracy is approximately **69.37%**. That figure describes the supplied project's test evaluation. Performance can vary on new text. The dashboard's percentages come from `predict_proba` and express the model's estimated distribution for one input.

## Run locally

Install Python 3.12 and open a terminal in the `Emotion-Classification` folder. On Windows PowerShell, run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open `http://localhost:8501` if Streamlit does not open a browser tab. Keep both included files in `models/`. The supplied `emotion_model.pkl` is included as `emotion_model_lr.pkl`.

## Test predictions

1. Open **Analyze**, enter an example from the table below, and click **Analyze Emotion**.
2. Verify the emotion name, analyzed text, UTC timestamp, five probability bars, and donut. Rounded percentages may add up to slightly more or less than 100%.
3. Open **History**, verify the new entry, and click **Clear History**.
4. Submit whitespace to see validation, and try typing beyond 5,000 characters to check the input limit.

| Example input | Observed prediction |
| --- | --- |
| The package arrived today. | Neutral |
| I am furious that you lied to me. This is completely unacceptable. | Anger |
| I am terrified and scared something terrible will happen. | Fear |
| I am so happy and excited! This is wonderful! | Joy |
| I feel so sad and lonely. I miss you and cannot stop crying. | Sadness |

## Upload to GitHub

Create an empty GitHub repository. From the project directory, initialize the repository and push the files. Replace the example remote with your own repository URL.

```bash
git init
git add .
git commit -m "Add Emotion AI Streamlit dashboard"
git branch -M main
git remote add origin https://github.com/YOUR-ACCOUNT/Emotion-Classification.git
git push -u origin main
```

Verify that GitHub shows `app.py`, `requirements.txt`, `assets/`, `.streamlit/`, and both `models/*.pkl` files. Load only trusted pickle files because pickle deserialization can execute code.

## Deploy to Streamlit Community Cloud

1. Connect your GitHub account and choose **Create app** in [Streamlit Community Cloud](https://share.streamlit.io/).
2. Choose the GitHub repository, branch `main`, and app file `app.py`.
3. Set Python **3.12** in **Advanced settings**, then click **Deploy**.
4. Open the app URL and run the prediction checks above. If startup fails, use the deployment logs to confirm the dependencies installed and both model files are present.

See the [Streamlit Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
