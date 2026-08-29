import numpy as np

# Minimum prediction score required to report an issue
THRESHOLD = 0.30


def analyse_predictions(predictions, image_statistics):

    # Store all detected quality issues
    issues = []

    # Check each predicted degradation type
    for issue_type, score in predictions.items():

        # Keep prediction scores between 0 and 1
        score = float(np.clip(score, 0, 1))

        # Only report issues above the detection threshold
        if score >= THRESHOLD:

            # Assign severity based on the predicted score
            if score >= 0.70:
                severity = "high"
            elif score >= 0.50:
                severity = "medium"
            else:
                severity = "low"

            # Generate an explanation using relevant image statistics
            if issue_type == "blur":
                explanation = ( f"Reduced sharpness detected. "
                    f"Laplacian variance: {image_statistics['sharpness']:.1f}")

            elif issue_type == "underexposure":
                explanation = (f"Low image brightness detected. "
                    f"Brightness: {image_statistics['brightness']:.1f}, "
                    f"dark pixels: {image_statistics['dark_pixel_ratio'] * 100:.1f}%")

            elif issue_type == "overexposure":
                explanation = (f"High image brightness detected. "
                    f"Brightness: {image_statistics['brightness']:.1f}, "
                    f"bright pixels: {image_statistics['bright_pixel_ratio'] * 100:.1f}%")

            elif issue_type == "noise":
                explanation = (f"Image noise was detected by the AI model. "
                    f"Contrast: {image_statistics['contrast']:.1f}")

            elif issue_type == "corruption":
                explanation = (f"Severe image degradation was detected by the AI model. "
                    f"Brightness: {image_statistics['brightness']:.1f}, "
                    f"contrast: {image_statistics['contrast']:.1f}, "
                    f"sharpness: {image_statistics['sharpness']:.1f}")

            elif issue_type == "defect":
                explanation = (f"A potential visual defect was detected by the AI model. "
                    f"Contrast: {image_statistics['contrast']:.1f}, "
                    f"saturation: {image_statistics['saturation']:.1f}")

            else:
                explanation = "Potential image-quality issue detected."

            # Add the detected issue and its details to the results
            issues.append({ "type": issue_type,
                "severity": severity,
                "severity_score": round(score, 3),
                "explanation": explanation })

    # Calculate the overall quality score from the highest degradation
    max_degradation = max(predictions.values())
    max_degradation = float(np.clip(max_degradation, 0, 1))

    if max_degradation < THRESHOLD:
        quality_score = 100
    else:
        # Convert the degradation score into a quality score from 0 to 100
        normalized_degradation = ((max_degradation - THRESHOLD)/ (1 - THRESHOLD))

        quality_score = round((1 - normalized_degradation) * 100)

    # Ensure the final score stays within the 0 to 100 range
    quality_score = max(0, min(100, quality_score))

    # Assign an overall quality label based on the quality score
    if quality_score >= 75:
        quality_label = "ACCEPTABLE"

    elif quality_score >= 50:
        quality_label = "DEGRADED"

    else:
        quality_label = "DEFECTIVE"

    # Return the final quality assessment
    return {"quality_score": quality_score, "quality_label": quality_label, "issues": issues}