from datetime import datetime, UTC
from io import BytesIO

from bson import ObjectId
from bson.errors import InvalidId
from flask import Flask, request, render_template, redirect, url_for, jsonify, send_file
from PIL import Image

from db.database import analyses_collection, fs, db
from ml.model import predict_image
from ml.analysis import analyse_predictions
from ml.image_statistics import calculate_image_statistics


app = Flask(__name__)

# Allowed image file formats
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

def allowed_file(filename):
    return ("." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS)


# FRONTEND ROUTES
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload")
def upload_page():
    return render_template("upload.html")


@app.route("/gallery")
def gallery_page():

    try:
        analyses = list(analyses_collection.find().sort("created_at", -1))

        return render_template("gallery.html", images=analyses)

    except Exception as e:
        return render_template("gallery.html", error="Unable to load gallery."), 500


@app.route("/result/<result_id>")
def result_page(result_id):

    try:
        analysis = analyses_collection.find_one({"_id": ObjectId(result_id)})

    except (InvalidId, Exception):
        return render_template("result.html", error="Invalid analysis ID."), 400

    if not analysis:
        return render_template("result.html", error="Analysis result not found"), 400

    return render_template( "result.html", prediction=analysis["prediction"], assessment=analysis["assessment"],
                           image_statistics=analysis["image_statistics"], image_id=analysis["image_id"] )


# REST API - IMAGE ANALYSIS
@app.route("/api/analyse", methods=["POST"])
def analyse_image():

    # Get the uploaded image file
    file = request.files.get("image")

    if not file or file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    # Validate the file extension
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Please upload JPG, JPEG, or PNG."}), 400
    
    # Read and validate image
    try:
        file_bytes = file.read()

        if not file_bytes:
            return jsonify({"error": "Uploaded file is empty."}), 400

        image_uploaded = Image.open(BytesIO(file_bytes))

        # Verify image integrity
        image_uploaded.verify()

        # Re-open the image after verification
        image_uploaded = Image.open(BytesIO(file_bytes)).convert("RGB")

    except Exception:
        return jsonify({"error": "Unable to read the uploaded image."}), 400

    
    # Run the model for prediction
    try:
        prediction = predict_image(image_uploaded)

        # Calculate image quality statistics
        image_statistics = calculate_image_statistics(image_uploaded)

        # Generate the final quality assessment
        assessment = analyse_predictions(prediction,image_statistics)

    except Exception as e:
        return jsonify({"error": "Unable to analyse the image."}), 500

    
    # Store image in GridFS
    try:
        image_id = fs.put(file_bytes,filename=file.filename,content_type=file.content_type)

        # Store the analysis result in MongoDB
        analysis = {"image_id": image_id,
            "filename": file.filename,
            "prediction": prediction,
            "assessment": assessment,
            "image_statistics": image_statistics,
            "created_at": datetime.now(UTC)}

        result = analyses_collection.insert_one(analysis)

    except Exception as e:
        return jsonify({"error": "Unable to save analysis result."}), 500

    # Return the analysis result as JSON
    return jsonify({"analysis_id": str(result.inserted_id),
        "image_id": str(image_id),
        "filename": file.filename,
        "prediction": prediction,
        "assessment": assessment,
        "image_statistics": image_statistics }), 201


# REST API - LIST PREVIOUS ANALYSES
@app.route("/api/analyses", methods=["GET"])
def list_analyses():

    try:
        analyses = (analyses_collection.find().sort("created_at", -1))

        results = []

        for analysis in analyses:

            results.append({
                "id": str(analysis["_id"]),
                "image_id": str(analysis["image_id"]),
                "filename": analysis.get("filename"),
                "quality_score": analysis.get(
                    "assessment", {}
                ).get("quality_score"),
                "quality_label": analysis.get(
                    "assessment", {}
                ).get("quality_label"),
                "created_at": (
                    analysis["created_at"].isoformat()
                    if analysis.get("created_at")
                    else None
                )
            })

        return jsonify({"results": results}), 200

    except Exception as e:
        return jsonify({"error": "Unable to retrieve analysis history."}), 500


# REST API - GET ONE PREVIOUS ANALYSIS
@app.route("/api/analyses/<analysis_id>", methods=["GET"])
def get_analysis(analysis_id):

    try:
        try:
            object_id = ObjectId(analysis_id)

        except InvalidId:
            return jsonify({"error": "Invalid analysis ID."}), 400

        analysis = analyses_collection.find_one({"_id": object_id})

        if not analysis:
            return jsonify({"error": "Analysis not found."}), 404

        return jsonify({
            "id": str(analysis["_id"]),
            "image_id": str(analysis["image_id"]),
            "filename": analysis.get("filename"),
            "prediction": analysis.get("prediction"),
            "assessment": analysis.get("assessment"),
            "image_statistics": analysis.get(
                "image_statistics"
            ),
            "created_at": (
                analysis["created_at"].isoformat()
                if analysis.get("created_at")
                else None
            )
        }), 200

    except Exception as e:
        return jsonify({"error": "Unable to retrieve analysis."}), 500


# REST API - GET IMAGE
@app.route("/api/images/<image_id>", methods=["GET"])
def get_image(image_id):

    try:
        try:
            object_id = ObjectId(image_id)

        except InvalidId:
            return jsonify({"error": "Invalid image ID."}), 400

        image = fs.get(object_id)

        return send_file(BytesIO(image.read()),mimetype=image.content_type)

    except Exception as e:
        return jsonify({"error": "Image not found."}), 404


# HEALTH CHECK
@app.route("/health", methods=["GET"])
def health():

    try:
        db.command("ping")
        return jsonify({"status": "healthy", "database": "connected"}), 200

    except Exception:
        return jsonify({"status": "unhealthy", "database": "unavailable"}), 503


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8000)