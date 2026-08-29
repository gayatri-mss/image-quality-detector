import cv2
import numpy as np


def calculate_image_statistics(image):

    # Convert the PIL image to a NumPy array
    image = np.array(image)

    # Convert the RGB image to grayscale for intensity-based measurements
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Calculate average pixel intensity as a measure of brightness
    brightness = np.mean(gray)

    # Calculate pixel intensity variation as a measure of contrast
    contrast = np.std(gray)

    # Calculate Laplacian variance as a measure of image sharpness
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Calculate the proportion of very dark pixels
    dark_pixel_ratio = np.mean(gray < 30)

    # Calculate the proportion of very bright pixels
    bright_pixel_ratio = np.mean(gray > 225)

    # Convert the image to HSV to measure colour saturation
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    # Calculate the average saturation value
    saturation = np.mean(hsv[:, :, 1])

    # Return the calculated image statistics
    return { "brightness": float(brightness),
        "contrast": float(contrast),
        "sharpness": float(sharpness),
        "dark_pixel_ratio": float(dark_pixel_ratio),
        "bright_pixel_ratio": float(bright_pixel_ratio),
        "saturation": float(saturation)}