# Audio Deepfake Detection Backend

This is the backend for the Audio Deepfake Detection project. It provides a simple API built with FastAPI that processes uploaded audio files to determine if they are Real or Fake.

## Setup Instructions

These instructions will guide any teammate through setting up this project on their own laptop (Windows, Mac, or Linux).

### 1. Prerequisites
Make sure you have Python installed on your computer. You can check by running this in your terminal:
```bash
python --version
```
*(If this fails, try `python3 --version` instead).*

### 2. Create a Virtual Environment
A virtual environment is like an isolated sandbox for your project. This ensures your project's dependencies don't mix with other projects on your laptop.

**For Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**For macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```
*(You will know it worked if you see `(venv)` at the start of your terminal line).*

### 3. Install Dependencies
Now that you are inside your virtual sandbox, install the required packages using our requirement list:

```bash
pip install -r requirements.txt
```
*(This will install FastAPI, librosa, and everything else you need!)*

### 4. Running the Backend
To start the server, open your terminal (ensure your `venv` is activated) and run:

```bash
uvicorn app:app --reload
```
- `app:app` tells the server to look in `app.py` for the app instance.
- `--reload` tells the server to automatically restart if you save any code changes.

### 5. Testing the API
Once the server is running, you can test it directly in your browser! FastAPI automatically generates a beautiful testing page.

1. Open your web browser.
2. Go to: **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**
3. You will see a `POST /predict` endpoint. Click on it, then click **"Try it out"**. You can upload an audio file and hit **"Execute"** to test your backend.

---

### Understanding the Code Structure
- **`app.py`**: The core API server logic.
- **`predict_model(features)` in `app.py`**: This function is where you will plug in your future AI model. It currently returns a dummy `{"prediction": "Fake", "confidence": 0.85}` to help you link the frontend up.
- **`requirements.txt`**: The shopping list of packages this project needs to run.
