# AI-Powered Image Quality & Defect Detection

## Overview

A full-stack AI application that accepts an image and evaluates its visual quality.

The application detects:

- Blur / insufficient sharpness
- Underexposure
- Overexposure
- Image noise
- Severe degradation / corruption
- Potential visual defects

It returns an overall quality score, quality label, detected issues, severity, and image statistics.

The application uses a locally trained PyTorch model and does not rely on external AI or vision APIs.

## Setup

### Requirements

- Python 3.11+
- Docker and Docker Compose

### Docker

Create a `.env` file in the project root:

```env
MONGO_URI=mongodb://mongo:27017
MONGO_DB=image_quality
```

Build and start the application:

```bash
docker compose up --build
```

Open:

```text
http://localhost:8000
```

The application and MongoDB run as separate Docker services. MongoDB data is persisted using a Docker volume.

To stop the application:

```bash
docker compose down
```

## Technical Approach

A **ResNet-18** model was selected as a lightweight transfer-learning approach suitable for image-quality assessment within the assessment's time and deployment constraints. A pretrained ImageNet ResNet-18 was used as the starting point, with its final classification layer replaced with six outputs corresponding to the required degradation types.

Rather than using a separate model for each issue, the application uses a **multi-output regression approach**. Each output represents the predicted severity of one degradation between `0` and `1`:

```text
blur
underexposure
overexposure
noise
corruption
defect
```

### Data Preparation

ImageNet Mini was used as the source of clean images. Controlled degradations were synthetically applied to these images to create labelled examples for each quality condition. This provides known severity values for training while avoiding reliance on external AI or vision services.

The generated degradations include Gaussian blur, underexposure, overexposure, Gaussian noise, combined severe degradation, and local visual defects.

The data was separated into training, validation, and testing sets. The test set uses images from the separate ImageNet validation split to evaluate performance on unseen source images.

### Training

The model was trained using PyTorch with **MSE loss** because the target values represent degradation severity rather than only discrete class labels. Adam Optimizer was used for optimisation with a learning rate of `0.0001`, batch size `64`, and 40 training epochs. A StepLR scheduler was used to gradually reduce the learning rate.

The model with the lowest validation loss was saved as `best_model.pth`.

The complete training and evaluation process is provided in:

```text
training/model.ipynb
```

## Evaluation

The model was evaluated on **3,500 test samples generated from 500 unseen images from the separate ImageNet validation set**. Since the model predicts a continuous degradation severity score, regression metrics were used to measure prediction error. The predictions were also converted into binary degraded/not-degraded decisions using a threshold of `0.30`, allowing classification metrics to be calculated.

### Overall Results

| Metric | Result |
| ------ | -----: |
| MAE    | 0.0526 |
| MSE    | 0.0083 |
| RMSE   | 0.0909 |
| R²     | 0.8310 |

The overall **MAE of 0.0526** indicates that the predicted degradation severity differs from the target severity by approximately 0.05 on average. The **RMSE of 0.0909** indicates that larger prediction errors are relatively limited overall. An **R² of 0.8310** indicates that the model explains approximately 83% of the variation in the degradation severity targets on the test data.

### Per-Degradation Results

| Degradation   |    MAE |   RMSE |     R² |
| ------------- | -----: | -----: | -----: |
| Blur          | 0.0491 | 0.0830 | 0.8495 |
| Underexposure | 0.0576 | 0.0937 | 0.8133 |
| Overexposure  | 0.0783 | 0.1259 | 0.6670 |
| Noise         | 0.0467 | 0.0808 | 0.8661 |
| Corruption    | 0.0344 | 0.0578 | 0.9575 |
| Defect        | 0.0496 | 0.0905 | 0.8329 |

The model performs best on **corruption**, with the lowest MAE (`0.0344`), lowest RMSE (`0.0578`), and highest R² (`0.9575`). This indicates that the severe degradation pattern used for training was relatively easy for the model to distinguish.

**Noise** and **blur** also show strong performance, with R² values of `0.8661` and `0.8495` respectively.

**Overexposure** is the most challenging degradation. It has the highest MAE (`0.0783`) and RMSE (`0.1259`) and the lowest R² (`0.6670`). This suggests that the model has more difficulty estimating the severity of overexposure than the other degradation types.

### Binary Classification Results

Using a severity threshold of `0.30`, predictions were classified as either normal or degraded.

| Degradation   | Accuracy | Precision | Recall | F1-score |
| ------------- | -------: | --------: | -----: | -------: |
| Blur          |   97.51% |    85.92% | 92.43% |   89.06% |
| Underexposure |   96.80% |    83.91% | 89.68% |   86.70% |
| Overexposure  |   95.86% |    82.29% | 80.41% |   81.34% |
| Noise         |   98.06% |    91.71% | 90.77% |   91.24% |
| Corruption    |   99.63% |    99.19% | 98.20% |   98.69% |
| Defect        |   97.51% |    93.46% | 84.48% |   88.75% |

The classification results show that the model can reliably identify the presence of most degradation types. **Corruption** performs particularly strongly, achieving an F1-score of `98.69%`.

**Noise** also performs well, with an F1-score of `91.24%` and precision of `91.71%`.

The lower performance for **overexposure** is consistent with its regression results, with an F1-score of `81.34%`. Its recall of `80.41%` indicates that some overexposed images are not detected at the selected threshold.

For **defect**, precision is high at `93.46%`, while recall is lower at `84.48%`. This means that when the model predicts a defect it is usually correct, but it misses some of the synthetic defects.

### Confusion Matrices

The confusion matrices provide further insight into the classification results.

The corruption classifier produced only **4 false positives and 9 false negatives**, corresponding to its strong overall performance.

Overexposure produced **68 false positives and 77 false negatives**, making it the most difficult degradation to classify. This is consistent with its lower precision, recall, and F1-score.

The defect classifier produced **24 false positives and 63 false negatives**, indicating that some synthetic local defects were difficult for the model to identify.

### Failure Cases

The five test samples with the highest mean prediction error were examined individually.

The failure cases show that the model can sometimes confuse different degradation types or underestimate severe local defects. For example, one sample with a corruption severity of `0.823` was predicted as only `0.051` corruption while incorrectly predicting a relatively high underexposure score of `0.648`.

Other difficult cases involved synthetic defects with high actual severity but substantially lower predicted defect scores. One defect with an actual severity of `0.873` was predicted at only `0.026`.

An overexposure failure was also identified where the actual severity was `0.922` but the predicted severity was only `0.004`.

These examples demonstrate that although the aggregate metrics are strong, the model can still struggle with certain visual patterns and with distinguishing between different types of degradation.

### Limitations

The evaluation uses synthetically generated degradation applied to ImageNet images. Therefore, the results demonstrate performance on the controlled degradation conditions used during training and testing and may not fully represent performance on naturally occurring camera defects or image-quality problems.

The `defect` and `corruption` categories represent synthetic potential visual defects and severe degradation rather than specific real-world physical defects.

### Model Loading

When the Flask application starts, the ResNet-18 architecture is recreated and the trained weights from `models/best_model.pth` are loaded using PyTorch. The model is moved to the available device and set to evaluation mode. It remains loaded while the application is running so it can be used for incoming analysis requests.

### Inference and Decision Making

When an image is uploaded, it is resized to `224 × 224`, converted to a tensor, and normalized using the ImageNet mean and standard deviation before being passed to the trained model.

The model produces six degradation severity scores between `0` and `1`, corresponding to blur, underexposure, overexposure, noise, corruption, and defect. A score of `0.30` or higher is considered a detected issue. Detected issues are assigned low, medium, or high severity based on their score.

The highest predicted degradation score is used to calculate the overall quality score and quality label.

Classical computer-vision statistics including brightness, contrast, sharpness, dark-pixel ratio, bright-pixel ratio, and saturation are also calculated. These statistics are displayed alongside the model predictions to provide interpretable information about the image.

## Explainability

The application provides interpretable information alongside the AI model's predictions. For each analysed image, classical image statistics including brightness, contrast, sharpness, dark-pixel ratio, bright-pixel ratio, and saturation are calculated.

Detected issues also include a severity score and an explanation based on the relevant image statistics. For example, blur decisions include the Laplacian variance as a measure of image sharpness, while exposure decisions include brightness and the proportion of dark or bright pixels.

This provides additional context for the model's quality assessment without relying on external AI services.

## API

### Analyse Image

```http
POST /api/analyse
```

Accepts an image using the `image` multipart form field.

Example:

```bash
curl -X POST \
  -F "image=@sample_images/image_4_blur.jpg" \
  http://localhost:8000/api/analyse
```

Returns a JSON response containing:

- Analysis ID
- Image ID
- Model predictions
- Quality assessment
- Image statistics

```json
{"analysis_id": "<analysis_id>",
"image_id": "<image_id>",
  "filename": "image_4_blur.jpg",
  "prediction": {
    "blur": 0.704,
    "underexposure": 0.0,
    "overexposure": 0.0,
    "noise": 0.0,
    "corruption": 0.0,
    "defect": 0.031
  },
  "assessment": {
    "quality_score": 42,
    "quality_label": "DEFECTIVE",
    "issues": [
      {
        "type": "blur",
        "severity": "high",
        "severity_score": 0.704,
        "explanation": "Reduced sharpness detected. Laplacian variance: 3.7"
      }
    ]
  },
  "image_statistics": {
    "brightness": 119.72,
    "contrast": 40.69,
    "sharpness": 3.74,
    "dark_pixel_ratio": 0.00384,
    "bright_pixel_ratio": 0.000176,
    "saturation": 49.51
  }
}
```

### Retrieve Analysis History

```http
GET /api/analyses
```

Returns previously stored analyses.

### Retrieve Previous Analysis

```http
GET /api/analyses/<analysis_id>
```

Returns a specific analysis result.

### Retrieve Image

```http
GET /api/images/<image_id>
```

Returns the stored uploaded image.

### Health Check

```http
GET /health
```

Returns the health of the MongoDB connection

## Database Setup

MongoDB is used to persist analysis results.

The database is started automatically as part of Docker Compose. No manual database or collection creation is required.

- Analysis results are stored in the `analyses` collection.
- Uploaded images are stored using MongoDB GridFS.
- Collections and GridFS storage are created automatically when data is first written.
- MongoDB data is persisted using the `mongo_data` Docker volume.

MongoDB connection settings are configured through the `.env` file:

```env
MONGO_URI=mongodb://mongo:27017
MONGO_DB=image_quality
```

## Error Handling

The API validates uploaded files and handles:

- Missing files
- Empty files
- Unsupported file types
- Invalid or unreadable images
- Invalid analysis IDs
- Missing analysis results
- Database and analysis errors

Appropriate HTTP status codes and JSON error messages are returned.

## Sample Images

The `sample_images/` directory contains sample images demonstrating the different image-quality conditions used by the application.

The samples include:

* Clean images
* Blur
* Underexposure
* Overexposure
* Noise
* Corruption / severe degradation
* Potential visual defects

The images are provided across five source-image sets, with filenames following the format:

```text
image_<number>_<condition>.jpg
```

## Deployment

The application is containerized using Docker.

`docker-compose.yaml` starts:

- Flask application
- MongoDB database

The Flask application listens on port `8000`, and `/health` provides a service health check.

The complete source code, trained model, training notebook, sample images, Docker configuration, and dependency requirements are included in the submission.
