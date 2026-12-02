# Handwritten Digit Recognition

A Streamlit app that recognizes handwritten digits with an MNIST-trained
scikit-learn multilayer perceptron. The existing drawing and upload UI is
unchanged.

## Install, train, and run on Windows

In PowerShell:

```powershell
Set-Location 'C:\DL project'
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe .\train_model.py
.\.venv\Scripts\python.exe -m streamlit run .\app.py
```

The first training run reads MNIST from the local Keras dataset cache or
downloads it from the official Keras dataset host, trains the classifier, tests
it on the MNIST test split, and saves `digit_model.joblib` beside the scripts.
The Streamlit app loads that file when a prediction is requested. Press
`Ctrl+C` in the terminal to stop the app.

The environment uses Python 3.10.0. Use its explicit executable rather than
the system `python` command, which is Python 3.14.7. Activation is optional;
if desired, the PowerShell activation command is:

```powershell
Set-Location 'C:\DL project'
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, do not change execution-policy or Application
Control settings. The explicit `.\.venv\Scripts\python.exe` commands above do
not require activation.

## Why the app uses scikit-learn

TensorFlow import is blocked by Windows Application Control at
`.venv\Lib\site-packages\ml_dtypes\_ml_dtypes_ext.cp310-win_amd64.pyd`.
The official CPU-only PyTorch package was also tested, but Windows Application
Control blocked `torch\lib\torch_python.dll` (or one of its dependencies) on
import. The project therefore uses scikit-learn's `MLPClassifier`; it does not
need TensorFlow or PyTorch for training or prediction.

The old `model.h5` remains in the project but is no longer used. Training
creates `digit_model.joblib`; the existing Streamlit interface reports the
predicted digit and confidence using that classifier.

## Deploy on Streamlit Community Cloud

The app and `requirements.txt` are at the repository root. The trained
`digit_model.joblib` is required at runtime, so include it in GitHub. The
`.gitignore` excludes the local virtual environment, secrets file, and unused
TensorFlow `model.h5`, but keeps the trained MLP model.

1. Create a GitHub repository and push the project files to it. Do not upload
   `.venv` or any secrets.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and choose
   **Create app**.
3. Select the GitHub repository, branch, and `app.py` as the entry point.
4. In **Advanced settings**, choose Python 3.12 (the Community Cloud default)
   and deploy.

The dependency versions are pinned to those used to train and test the saved
model. Community Cloud runs on Linux; the Windows-trained scikit-learn model
has not yet been tested on that remote runtime. If the deployment log reports
a model deserialization error, retrain and save the model in a matching Linux
runtime before redeploying.

## Files

- `app.py` - Streamlit user interface and image prediction code.
- `train_model.py` - MNIST download, MLP training, test evaluation, and model
  saving.
- `digit_model.joblib` - generated scikit-learn model.
- `model.h5` - previous Keras model; unused and excluded from deployment.
- `mnist_cnn_colab.ipynb` - optional earlier TensorFlow-based Colab notebook;
  it is not used by the local app.
