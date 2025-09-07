from setuptools import setup, find_packages

setup(
    name="yolov8_gcb",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "ultralytics",
        "numpy",
        "opencv-python",
        "torch",
        "torchvision",
    ],
)
