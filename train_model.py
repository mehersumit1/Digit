"""Train and save a beginner-friendly MNIST digit classifier."""

import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier


MODEL_PATH = Path(__file__).with_name("digit_model.joblib")
MNIST_PATH = Path.home() / ".keras" / "datasets" / "mnist.npz"
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_MD5 = "8a61469f7ea1b51cbae51d4f78837e45"


def load_mnist() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    MNIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    download_path = MNIST_PATH.with_suffix(".download")

    if not MNIST_PATH.exists():
        print("Downloading the MNIST dataset from the official Keras dataset host...")
        urlretrieve(MNIST_URL, download_path)
        download_path.replace(MNIST_PATH)

    checksum = hashlib.md5(MNIST_PATH.read_bytes()).hexdigest()
    if checksum != MNIST_MD5:
        raise ValueError(f"MNIST archive checksum did not match: {MNIST_PATH}")

    with np.load(MNIST_PATH) as dataset:
        return (
            dataset["x_train"],
            dataset["y_train"],
            dataset["x_test"],
            dataset["y_test"],
        )


def main() -> None:
    x_train, y_train, x_test, y_test = load_mnist()
    x_train = x_train.reshape(-1, 28 * 28).astype(np.float32) / 255.0
    x_test = x_test.reshape(-1, 28 * 28).astype(np.float32) / 255.0

    model = MLPClassifier(
        hidden_layer_sizes=(128,),
        activation="relu",
        solver="adam",
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=20,
        early_stopping=True,
        n_iter_no_change=3,
        random_state=42,
        verbose=True,
    )
    print("Training the MNIST multilayer perceptron...")
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Test accuracy: {accuracy:.2%}")
    joblib.dump(model, MODEL_PATH, compress=3)
    print(f"Saved trained model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
