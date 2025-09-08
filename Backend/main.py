# Import necessary libraries
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import tensorflow as tf
from PIL import Image
import numpy as np
import io

# Initialize FastAPI app
app = FastAPI(
    title="Coffee Disease Detection API",
    description="A REST API for detecting diseases in coffee leaves using a trained model.",
    version="1.0.0"
)

# Define the disease classes
# Make sure these match the order of your model's output
CLASS_NAMES = ['Coffee_Rust', 'Red_Spider_Mite', 'Healthy', 'Coffee_Berry_Disease']

# Global variable for the model to load it once at startup
model = None

# Set the target image size for the model
# Replace with the size your model was trained on (e.g., 224x224)
TARGET_SIZE = (224, 224)

# Load the model when the application starts
@app.on_event("startup")
def load_model():
    """
    Load the pre-trained TensorFlow/Keras model.
    This function is called only once when the server starts.
    """
    global model
    try:
        model_path = 'models/your_model.h5'  # Make sure this path is correct
        model = tf.keras.models.load_model(model_path)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None # Set to None to handle errors later

# Define the root endpoint
@app.get("/")
def home():
    """
    A simple welcome message for the API root.
    """
    return {"message": "Welcome to the Coffee Disease Detection API!"}

# Define the main prediction endpoint
@app.post("/predict")
async def predict_disease(file: UploadFile = File(...)):
    """
    Accepts an image file and returns the predicted coffee disease.
    """
    # Check if the model is loaded
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded. Please check the server logs.")

    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an image.")

    try:
        # Read the image from the uploaded file
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Preprocess the image
        image = image.resize(TARGET_SIZE)
        image_array = np.asarray(image)
        image_array = image_array / 255.0  # Normalize pixel values
        
        # Add a batch dimension (required by the model)
        image_array = np.expand_dims(image_array, axis=0)
        
        # Make the prediction
        predictions = model.predict(image_array)
        
        # Get the predicted class index and confidence
        predicted_index = np.argmax(predictions, axis=1)[0]
        confidence = float(np.max(predictions))
        
        # Get the class name using the index
        predicted_disease = CLASS_NAMES[predicted_index]
        
        # Return the prediction as a JSON response
        return JSONResponse(content={
            "filename": file.filename,
            "prediction": predicted_disease,
            "confidence": confidence
        })

    except Exception as e:
        # Log the error for debugging purposes
        print(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="An error occurred during prediction.")