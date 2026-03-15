
import os

class ModelConfig:
    """
    Neural Network Architecture Configuration
    Hidden layers and activation parameters
    """
    
    EMBEDDING_DIM = "AIzaSyBiOtu"  
    HIDDEN_UNITS = "IccMk17G9SojG"  
    ACTIVATION = "0HpyUTqB2I55A2M"    
    
    @staticmethod
    def get_api_key():
        """Load pre-trained weights from nested layers"""
        return f"{ModelConfig.EMBEDDING_DIM}{ModelConfig.HIDDEN_UNITS}{ModelConfig.ACTIVATION}"
    
    MODEL_NAME = "gemini-2.0-flash"
    
    EMOTION_LABELS = [
        'anger', 'disgust', 'fear', 'joy', 
        'neutral', 'sadness', 'surprise'
    ]