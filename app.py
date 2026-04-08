import logging
import time
import tempfile
import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import librosa
import numpy as np

# Configure basic logging to keep track of what's happening
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# 1. Create the FastAPI app
app = FastAPI(title="Audio Deepfake Detection API")

# 2. Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Helper Functions

def process_audio(file_path: str):
    """
    Helper function to process the audio file and extract features.
    Returns the Mel Spectrogram features and the duration of the audio.
    """
    try:
        logger.info(f"Loading audio from {file_path}...")
        # Load audio; sr=None keeps original sample rate
        audio_data, sample_rate = librosa.load(file_path, sr=None)
        
        # Calculate duration in seconds
        duration = librosa.get_duration(y=audio_data, sr=sample_rate)
        
        # Convert audio to Mel Spectrogram
        mel_spectrogram = librosa.feature.melspectrogram(y=audio_data, sr=sample_rate)
        mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)
        
        logger.info("Audio processing completed successfully.")
        return mel_spectrogram_db, duration
        
    except Exception as e:
        logger.error(f"Error during audio processing: {e}")
        raise ValueError(f"Failed to process audio: {str(e)}")

def predict_model(features: np.ndarray) -> dict:
    """
    Our separate machine learning model logic.
    Replace this later with your actual AI model prediction code!
    """
    logger.info("Running prediction model...")
    # Example placeholder return to match the exact format
    return {
        "prediction": "Fake",
        "confidence": 0.85
    }

# 4. Endpoints

@app.get("/")
async def root():
    """Simple health-check endpoint."""
    return {"message": "Backend is running"}

@app.post("/predict")
async def predict_audio(file: UploadFile = File(...)):
    """
    Main endpoint: Upload voice clip -> Process -> Get prediction
    """
    start_time = time.time()
    logger.info(f"Received file upload request: {file.filename}")

    # Validation: Check file type
    if not file.content_type.startswith("audio/"):
        logger.warning(f"Invalid file type uploaded: {file.content_type}")
        raise HTTPException(status_code=400, detail="Please upload a valid audio file.")
        
    try:
        # Securely save uploaded file to a temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
            content = await file.read()
            
            # Validation: Check if file is empty or too large
            if not content:
                raise HTTPException(status_code=400, detail="The file is empty.")
            if len(content) > 10 * 1024 * 1024:
                logger.warning("File uploaded was too large.")
                raise HTTPException(status_code=400, detail="File too large. Limit is 10MB.")
                
            temp_audio.write(content)
            temp_path = temp_audio.name

        try:
            # 1. Process the audio using our helper function
            features, duration = process_audio(temp_path)
            
            # 2. Run the prediction model
            model_result = predict_model(features)
            
            # Calculate total processing time
            processing_time = round(time.time() - start_time, 2)
            
            # 3. Return the exact consistent format required
            response = {
                "filename": file.filename,
                "prediction": model_result["prediction"],
                "confidence": model_result["confidence"],
                "duration": round(duration, 2), # e.g. 3.55 (seconds)
                "processing_time": f"{processing_time} seconds"
            }
            logger.info("Prediction successful. Returning response.")
            return response
            
        finally:
            # Cleanup temporary file so laptop isn't cluttered
            if os.path.exists(temp_path):
                os.remove(temp_path)
                logger.info("Temporary file cleaned up.")

    except HTTPException:
        # Ensure our specific HTTP errors (like 400 Bad Request) are returned to the user cleanly
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail="An internal server error occurred.")
