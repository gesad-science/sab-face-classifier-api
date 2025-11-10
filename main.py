from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from PIL import Image
import io
import base64
import pickle
import numpy as np
from typing import List, Optional
import tensorflow as tf
from tensorflow import keras
import os

app = FastAPI()

# Model configuration
MODEL_PATH = "static/ConectaMobileNetV2_versao2.h5"
CLASS_NAMES_PATH = "static/class_names.pkl"
IMG_SIZE = (224, 224)  # Standard MobileNetV2 input size

# Global variables for model and class names
model: Optional[keras.Model] = None
class_names: Optional[list] = None

def load_model_and_classes():
    """Load the MobileNetV2 model and class names from static folder"""
    global model, class_names
    
    try:
        # Load the trained model
        if os.path.exists(MODEL_PATH):
            print(f"Loading model from {MODEL_PATH}")
            model = keras.models.load_model(MODEL_PATH)
            print(f"Model loaded successfully. Input shape: {model.input_shape}")
        else:
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
        
        # Load class names
        if os.path.exists(CLASS_NAMES_PATH):
            print(f"Loading class names from {CLASS_NAMES_PATH}")
            with open(CLASS_NAMES_PATH, 'rb') as f:
                class_names = pickle.load(f)
            print(f"Class names loaded: {class_names}")
        else:
            raise FileNotFoundError(f"Class names file not found at {CLASS_NAMES_PATH}")
            
    except Exception as e:
        print(f"Error loading model or class names: {str(e)}")
        raise e

def preprocess_image(image: Image.Image) -> np.ndarray:
    """Preprocess image for MobileNetV2 model"""
    # Resize image to model input size
    image = image.resize(IMG_SIZE)
    
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Convert to numpy array and normalize
    img_array = np.array(image, dtype=np.float32)
    
    # MobileNetV2 preprocessing (normalize to [-1, 1])
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

def predict_image(image: Image.Image) -> tuple[str, float]:
    """Make prediction using the loaded model"""
    global model, class_names
    
    if model is None or class_names is None:
        raise ValueError("Model or class names not loaded")
    
    # Preprocess image
    processed_image = preprocess_image(image)
    
    # Make prediction
    predictions = model.predict(processed_image, verbose=0)
    
    # Get the predicted class and confidence
    predicted_class_idx = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_class_idx])
    predicted_class = class_names[predicted_class_idx]
    
    return predicted_class, confidence

# Load model and class names on startup
try:
    load_model_and_classes()
    print("✅ Model and class names loaded successfully!")
except Exception as e:
    print(f"❌ Failed to load model: {str(e)}")
    print("⚠️  API will start but classification endpoints will not work properly")

# Helper functions
def decode_base64_image(base64_string: str) -> bytes:
    """
    Decode base64 string to image bytes.
    Handles both with and without data URL prefix (data:image/jpeg;base64,)
    """
    try:
        # Remove data URL prefix if present
        if base64_string.startswith('data:image'):
            base64_string = base64_string.split(',', 1)[1]
        
        # Decode base64 to bytes
        image_bytes = base64.b64decode(base64_string)
        return image_bytes
    except Exception as e:
        raise ValueError(f"Invalid base64 image data: {str(e)}")

# Pydantic models for request/response
class ImageRequest(BaseModel):
    images: List[str]  # Array of base64 encoded images

class ImageResult(BaseModel):
    index: int
    classification: str
    confidence: float
    error: str = None

class ClassificationResponse(BaseModel):
    results: List[ImageResult]
    total_processed: int
    success_count: int
    error_count: int

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.get("/health")
def health_check():
    """Check if the model is loaded and ready"""
    model_status = "loaded" if model is not None else "not_loaded"
    classes_status = "loaded" if class_names is not None else "not_loaded"
    
    return {
        "status": "healthy" if (model is not None and class_names is not None) else "unhealthy",
        "model_status": model_status,
        "classes_status": classes_status,
        "class_count": len(class_names) if class_names else 0,
        "model_input_shape": model.input_shape if model else None
    }

@app.post("/v1/MobileNet", response_model=ClassificationResponse)
async def mobilenet_classify(request: ImageRequest):
    """
    Process an array of base64-encoded images for classification
    """
    results = []
    success_count = 0
    error_count = 0
    
    for index, base64_image in enumerate(request.images):
        try:
            # Decode base64 image
            image_data = decode_base64_image(base64_image)
            image = Image.open(io.BytesIO(image_data))
            
            # Make prediction using MobileNetV2 model
            if model is None or class_names is None:
                raise ValueError("Model not loaded properly")
            
            classification_result, confidence_score = predict_image(image)
            
            results.append(ImageResult(
                index=index,
                classification=classification_result,
                confidence=confidence_score
            ))
            success_count += 1
            
        except Exception as e:
            results.append(ImageResult(
                index=index,
                classification="error",
                confidence=0.0,
                error=str(e)
            ))
            error_count += 1
    
    return ClassificationResponse(
        results=results,
        total_processed=len(request.images),
        success_count=success_count,
        error_count=error_count
    )

@app.post("/v1/MobileNet/single")
async def mobilenet_classify_single(base64_image: str):
    """Process a single base64-encoded image"""
    try:
        # Decode base64 image
        image_data = decode_base64_image(base64_image)
        image = Image.open(io.BytesIO(image_data))
        
        # Make prediction using MobileNetV2 model
        if model is None or class_names is None:
            raise ValueError("Model not loaded properly")
        
        classification_result, confidence_score = predict_image(image)
        
        return {
            "classification": classification_result,
            "confidence": confidence_score,
            "image_size": image.size,
            "image_format": image.format
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

@app.post("/v1/MobileNet/upload")
async def mobilenet_classify_upload(file: UploadFile = File(...)):
    """Alternative endpoint for file uploads"""
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read and process image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Make prediction using MobileNetV2 model
        if model is None or class_names is None:
            raise ValueError("Model not loaded properly")
        
        classification_result, confidence_score = predict_image(image)
        
        return {
            "message": "Image processed successfully",
            "filename": file.filename,
            "image_size": image.size,
            "image_format": image.format,
            "classification": classification_result,
            "confidence": confidence_score
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")
