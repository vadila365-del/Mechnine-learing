from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib

app = Flask(__name__)

# Load model
model = joblib.load("model_decision_tree_heart.joblib")

# Load dataset
df = pd.read_csv("heart.csv")

@app.route('/')
def home():
    # Ambil semua nilai unik dari dataset
    unique_values = {
        "age": sorted(df['age'].unique()),
        "sex": sorted(df['sex'].unique()),
        "cp": sorted(df['cp'].unique()),
        "trestbps": sorted(df['trestbps'].unique()),
        "chol": sorted(df['chol'].unique()),
        "fbs": sorted(df['fbs'].unique()),
        "restecg": sorted(df['restecg'].unique()),
        "thalach": sorted(df['thalach'].unique()),
        "exang": sorted(df['exang'].unique()),
        "oldpeak": sorted(df['oldpeak'].unique()),
        "slope": sorted(df['slope'].unique()),
        "ca": sorted(df['ca'].unique()),
        "thal": sorted(df['thal'].unique())
    }
    return render_template('index.html', data=unique_values)

@app.route('/predict', methods=['POST'])
def predict():
    cols = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach',
            'exang','oldpeak','slope','ca','thal']

    features = [float(request.form[col]) for col in cols]
    final_features = np.array([features])
    prediction = model.predict(final_features)[0]

    result = "💔 Pasien TERINDIKASI mengidap penyakit jantung 💔" if prediction == 1 \
             else "💖 Pasien TIDAK mengidap penyakit jantung 💖"

    # Kirim lagi data unik agar form tetap tampil
    unique_values = {
        "age": sorted(df['age'].unique()),
        "sex": sorted(df['sex'].unique()),
        "cp": sorted(df['cp'].unique()),
        "trestbps": sorted(df['trestbps'].unique()),
        "chol": sorted(df['chol'].unique()),
        "fbs": sorted(df['fbs'].unique()),
        "restecg": sorted(df['restecg'].unique()),
        "thalach": sorted(df['thalach'].unique()),
        "exang": sorted(df['exang'].unique()),
        "oldpeak": sorted(df['oldpeak'].unique()),
        "slope": sorted(df['slope'].unique()),
        "ca": sorted(df['ca'].unique()),
        "thal": sorted(df['thal'].unique())
    }

    return render_template('index.html', 
                           prediction_text=result,
                           data=unique_values)

if __name__ == '__main__':
    app.run(debug=True)
