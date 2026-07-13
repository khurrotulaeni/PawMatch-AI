from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    MobileNetV2,
    decode_predictions
)
from groq_service import generate_cat_info
import numpy as np
import os

app = Flask(__name__)

# Load model sekali saat aplikasi dijalankan
model = load_model("models/cat_model.keras")
print("Model berhasil dimuat!")

# Model untuk mengecek apakah gambar adalah kucing
checker_model = MobileNetV2(weights="imagenet")
print("Checker berhasil dimuat!")

def is_cat(img_path):

    img = image.load_img(img_path, target_size=(224,224))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)

    preds = checker_model.predict(img, verbose=0)
    results = decode_predictions(preds, top=5)[0]

    cat_keywords = [
        "tabby",
        "tiger_cat",
        "Persian_cat",
        "Siamese_cat",
        "Egyptian_cat"
    ]

    print(results)

    for _, label, score in results:
        if label in cat_keywords:
            return True

    return False

def predict_cat(img_path):

    img = image.load_img(
        img_path,
        target_size=(150,150)
    )

    img = image.img_to_array(img)
    img = np.expand_dims(
        img,
        axis=0
    )

    img = preprocess_input(img)

    prediction = model.predict(img, verbose=0)
    predicted_class = np.argmax(prediction)
    confidence = float(np.max(prediction))

    class_labels = [
        "British_Shorthair",
        "Maine_Coon",
        "Persian",
        "Siamese",
        "Sphynx"
    ]

    if confidence < 0.70:
        return "Ras Tidak Diketahui", confidence

    return class_labels[predicted_class], confidence

@app.route("/")
def home():
    return render_template(
        "index.html",
        active_page="home"
    )

@app.route("/upload")
def upload():
    return render_template(
        "upload.html",
        active_page="upload"
    )
@app.route("/identify", methods=["POST"])
def identify():

    file = request.files["image"]

    upload_folder = "static/uploads"
    os.makedirs(upload_folder, exist_ok=True)

    filepath = os.path.join(
        upload_folder,
        file.filename
    )

    file.save(filepath)

    # Cek apakah gambar benar-benar kucing
    if not is_cat(filepath):
        return render_template(
            "result.html",
            image_path=filepath,
            breed="Bukan Kucing",
            confidence=0,
            cat_info=""
        )

    # Prediksi ras kucing
    breed, confidence = predict_cat(filepath)

    # Ambil informasi dari Gemini/grok
    cat_info = ""

    if breed != "Ras Tidak Diketahui":
        cat_info = generate_cat_info(breed)

    return render_template(
        "result.html",
        image_path=filepath,
        breed=breed,
        confidence=round(confidence * 100, 2),
        cat_info=cat_info
    )

@app.route("/perawatan")
def perawatan():
    return render_template(
        "perawatan.html",
        active_page="perawatan"
    )

@app.route("/artikel")
def artikel():
    return render_template(
        "artikel.html",
        active_page="artikel"
    )

if __name__ == "__main__":
    app.run(debug=True)