from flask import Flask, request, jsonify
from flask_cors import CORS

from werkzeug.utils import secure_filename
import os
import uuid

from chat_controller import chat_reply

app = Flask(__name__)
CORS(app)

# temp folder for uploaded images
UPLOAD_FOLDER = "temp_uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/chat", methods=["POST"])
def chat():
    text = None
    image_path = None

    # ----------- TEXT INPUT -----------
    if "text" in request.form:
        text = request.form.get("text")

    # ----------- IMAGE INPUT ----------
    if "image" in request.files:
        image = request.files["image"]
        if image.filename != "":
            filename = secure_filename(image.filename)
            unique_name = f"{uuid.uuid4()}_{filename}"
            image_path = os.path.join(UPLOAD_FOLDER, unique_name)
            image.save(image_path)

    # ----------- CHAT LOGIC ----------
    result = chat_reply(text=text, image_path=image_path)

    # cleanup image after prediction
    if image_path and os.path.exists(image_path):
        os.remove(image_path)

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)
