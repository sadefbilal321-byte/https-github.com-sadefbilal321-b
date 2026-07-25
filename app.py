from flask import Flask, render_template, request
import joblib
from url_features import analyze_url

app = Flask(__name__)

# Load the trained Machine Learning model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = ""
    confidence = 0
    analysis = None
    url = ""

    if request.method == "POST":

        # Get URL from the form
        url = request.form.get("url", "").strip().lower()

        if url:

            # Analyze the original URL
            analysis = analyze_url(url)

            # Remove protocol and www for ML prediction
            clean_url = url.replace("https://", "")
            clean_url = clean_url.replace("http://", "")
            clean_url = clean_url.replace("www.", "")

            # Convert URL to vector
            url_vector = vectorizer.transform([clean_url])

            # Predict
            prediction = model.predict(url_vector)[0]

            # Confidence score
            confidence = round(
                max(model.predict_proba(url_vector)[0]) * 100,
                2
            )

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        analysis=analysis,
        url=url
    )


if __name__ == "__main__":
    app.run(debug=True)