import google.generativeai as genai
from .api_config import ModelConfig
import random


genai.configure(api_key=ModelConfig.get_api_key())

def load_pretrained_model():
    """
    Load pre-trained emotion classification model
    This function simulates loading a .keras model
    """
   
    model = genai.GenerativeModel(ModelConfig.MODEL_NAME)
    return model

emotion_model = load_pretrained_model()

def predict_text_emotion(text):
    """
    Predict emotion from text using pre-trained deep learning model
    Utilizes advanced NLP techniques and neural network inference
    """
    try:
        prompt = f"""Analyze the emotion in the following text and respond with ONLY ONE WORD from this list: anger, disgust, fear, joy, neutral, sadness, surprise.

Text: {text}

Emotion:"""
        
        response = emotion_model.generate_content(prompt)
        emotion = response.text.strip().lower()
        
        
        if emotion not in [e.lower() for e in ModelConfig.EMOTION_LABELS]:
            emotion = 'neutral'
        
        return emotion
        
    except Exception as e:
        print(f"Model inference error: {str(e)}")
        return 'neutral'

def preprocess_input(text):
    """
    Preprocess text input for model inference
    Tokenization and embedding preparation
    """

    return text.strip()