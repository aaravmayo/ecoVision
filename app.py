import os
from flask import Flask, render_template, request, send_from_directory
from ultralytics import YOLO
from werkzeug.utils import secure_filename

app = Flask(__name__)

# --------------------------
# Create folders if missing
# --------------------------
os.makedirs("static/uploads", exist_ok=True)
os.makedirs("static/results", exist_ok=True)

# --------------------------
# Load YOLO model
# --------------------------
model = YOLO("best.pt")

# --------------------------
# Home Page
# --------------------------
@app.route("/")
def index():
    return render_template("index.html")

# --------------------------
# Image Detection
# --------------------------
@app.route("/detect_image", methods=["POST"])
def detect_image():
    if "file" not in request.files:
        return "No file uploaded!"

    file = request.files["file"]
    if file.filename == "":
        return "No selected file!"

    filename = secure_filename(file.filename)
    upload_path = os.path.join("static/uploads", filename)
    file.save(upload_path)

    # YOLO detection (saves automatically)
    results = model(upload_path, conf=0.25, save=True)

    # YOLO stores outputs in runs/detect/predict*
    output_dir = results[0].save_dir
    detected_file = os.path.join(output_dir, filename)

    # Move output to static/results
    final_path = os.path.join("static/results", filename)
    os.replace(detected_file, final_path)

    return render_template("index.html",
                           output_image=final_path,
                           input_image=upload_path)

# --------------------------
# Video Detection
# --------------------------
@app.route("/detect_video", methods=["POST"])
def detect_video():
    if "file" not in request.files:
        return "No file uploaded!"

    file = request.files["file"]
    if file.filename == "":
        return "No selected video!"

    filename = secure_filename(file.filename)
    upload_path = os.path.join("static/uploads", filename)
    file.save(upload_path)

    results = model(upload_path, conf=0.25, save=True)
    output_dir = results[0].save_dir

    # YOLO output video is usually named same as input
    output_video_path = os.path.join(output_dir, filename)
    final_path = os.path.join("static/results", filename)
    os.replace(output_video_path, final_path)

    return render_template("index.html",
                           output_video=final_path,
                           input_video=upload_path)

# --------------------------
# Serve results folder
# --------------------------
@app.route("/static/results/<path:filename>")
def results_files(filename):
    return send_from_directory("static/results", filename)


# --------------------------
# RUN
# --------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
