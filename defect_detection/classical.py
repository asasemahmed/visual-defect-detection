"""Method 1: compare an image with the average good image. OpenCV only, no neural network."""
from pathlib import Path

import cv2
import numpy as np

from .config import IMAGE_SIZE
from .data import list_images, load_image


class ClassicalDetector:
    FILE = "reference.npz"
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    losses = ()

    @staticmethod
    def prepare(image):
        """Step 1: grayscale, resize, Gaussian blur."""
        grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        grey = cv2.resize(grey, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(grey, (5, 5), 0)

    def fit(self, data_dir, category):
        """Step 2: the mean of the good images is the reference, and their differences give the threshold."""
        train, _ = list_images(data_dir, category)
        good = np.stack([self.prepare(load_image(path)) for path in train])
        self.reference = good.mean(axis=0).astype(np.uint8)
        differences = np.stack([self.difference(grey) for grey in good])
        self.pixel_threshold = float(np.percentile(differences, 99.9))
        return self

    def difference(self, grey):
        """Step 3: absolute difference to the reference, slightly smoothed."""
        return cv2.GaussianBlur(cv2.absdiff(grey, self.reference), (9, 9), 0)

    def segment(self, anomaly_map):
        """Steps 4 and 5: threshold, morphological opening, contours."""
        binary = np.uint8(anomaly_map > self.pixel_threshold) * 255
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self.kernel)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return binary, contours

    def predict(self, image):
        """Return the anomaly map and the anomaly score (defect area in pixels) of one RGB image."""
        anomaly_map = self.difference(self.prepare(image)).astype(np.float32)
        _, contours = self.segment(anomaly_map)
        return anomaly_map, float(sum(cv2.contourArea(contour) for contour in contours))

    def save(self, folder):
        np.savez(Path(folder) / self.FILE, reference=self.reference, pixel_threshold=self.pixel_threshold)

    def load(self, folder):
        saved = np.load(Path(folder) / self.FILE)
        self.reference, self.pixel_threshold = saved["reference"], float(saved["pixel_threshold"])
        return self
