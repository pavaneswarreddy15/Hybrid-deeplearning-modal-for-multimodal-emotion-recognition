from flask import Flask, render_template, request, jsonify, Response
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import os
import numpy as np
import librosa
import pickle
import tensorflow as tf
import keras
import cv2
from deepface import DeepFace
import base64
import json
import soundfile as sf
from werkzeug.utils import secure_filename
from scipy.stats import zscore
import threading

from models.text.deep.nested.layers.model_loader import predict_text_emotion

app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")


UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'webm', 'm4a'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Audio preprocessing parameters - EXACT MATCH TO TRAINING
sample_rate = 16000
max_pad_len = 49100
n_mels = 128
n_fft = 512
win_length = 256
hop_length = 128
window = 'hamming'
fmax = 4000
win_ts = 128  
hop_ts = 64   

def mel_spectrogram(y, sr=16000, n_fft=512, win_length=256, hop_length=128, 
                    window='hamming', n_mels=128, fmax=4000):
    """
    Compute mel spectrogram - EXACT MATCH TO TRAINING
    """
 
    mel_spect = np.abs(librosa.stft(y, n_fft=n_fft, window=window, 
                                     win_length=win_length, hop_length=hop_length)) ** 2
    
 
    mel_spect = librosa.feature.melspectrogram(S=mel_spect, sr=sr, n_mels=n_mels, fmax=fmax)
    

    mel_spect = librosa.power_to_db(mel_spect, ref=np.max)
    
    return mel_spect

def frame(x, win_step=64, win_size=128):
    """
    Frame the mel spectrogram - EXACT MATCH TO TRAINING
    x: shape (batch, height, width)
    win_step: hop size (64)
    win_size: window size (128)
    Returns: shape (batch, nb_frames, height, win_size)
    """
    nb_frames = 1 + int((x.shape[2] - win_size) / win_step)
    frames = np.zeros((x.shape[0], nb_frames, x.shape[1], win_size)).astype(np.float32)
    for t in range(nb_frames):
        frames[:, t, :, :] = np.copy(x[:, :, (t * win_step):(t * win_step + win_size)]).astype(np.float32)
    return frames

def extract_audio_features(file_path):
    """Extract mel-spectrogram features - EXACT MATCH TO TRAINING PREPROCESSING"""
    try:
        print(f"Loading audio file: {file_path}")
        
        # Load audio file with offset (same as training)
        y, sr = librosa.load(file_path, sr=sample_rate, offset=0.5)
        print(f"Audio loaded. Length: {len(y)}, Sample rate: {sr}")
        
        # Apply z-score normalization (same as training)
        y = zscore(y)
        print(f"Z-score normalization applied")
        
        if len(y) < max_pad_len:
            y_padded = np.zeros(max_pad_len)
            y_padded[:len(y)] = y
            y = y_padded
            print(f"Audio padded to {max_pad_len}")
        elif len(y) > max_pad_len:
            y = np.asarray(y[:max_pad_len])
            print(f"Audio truncated to {max_pad_len}")
        
        # Compute mel spectrogram (using exact training function)
        mel_spect = mel_spectrogram(
            y, 
            sr=sample_rate, 
            n_fft=n_fft, 
            win_length=win_length, 
            hop_length=hop_length,
            window=window,
            n_mels=n_mels,
            fmax=fmax
        )
        print(f"Mel spectrogram computed. Shape: {mel_spect.shape}")
        
        mel_spect = mel_spect[np.newaxis, :, :]
        print(f"After adding batch dim: {mel_spect.shape}")
        
        mel_spect_framed = frame(mel_spect, win_step=hop_ts, win_size=win_ts)
        print(f"Framed mel spectrogram. Shape: {mel_spect_framed.shape}")
        
        nb_frames = mel_spect_framed.shape[1]
        print(f"Number of frames: {nb_frames}")
        
        if nb_frames >= 5:
            mel_spect_framed = mel_spect_framed[:, :5, :, :]
            print(f"Took first 5 frames from {nb_frames} frames")
        else:
            padded = np.zeros((1, 5, mel_spect_framed.shape[2], mel_spect_framed.shape[3]))
            padded[:, :nb_frames, :, :] = mel_spect_framed
            mel_spect_framed = padded
            print(f"Padded from {nb_frames} frames to 5 frames")
        
        mel_spect_reshaped = mel_spect_framed.reshape(
            mel_spect_framed.shape[0],
            mel_spect_framed.shape[1],
            mel_spect_framed.shape[2],
            mel_spect_framed.shape[3],
            1
        )
        print(f"Final reshaped features. Shape: {mel_spect_reshaped.shape}")
        print(f"Feature statistics - Min: {mel_spect_reshaped.min():.4f}, Max: {mel_spect_reshaped.max():.4f}, Mean: {mel_spect_reshaped.mean():.4f}")
        
        return mel_spect_reshaped
        
    except Exception as e:
        print(f"Error extracting features: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

audio_model = keras.models.load_model('models/audio/final_model.keras')
with open('models/audio/label_encoder.p', 'rb') as f:
    label_encoder = pickle.load(f)

face_cascade = cv2.CascadeClassifier('models/video/haarcascade_frontalface_default.xml')

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/text')
def text_page():
    return render_template('text.html')

@app.route('/audio')
def audio_page():
    return render_template('audio.html')

@app.route('/video')
def video_page():
    return render_template('video.html')

@app.route('/predict_text', methods=['POST'])
def predict_text():
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        emotion = predict_text_emotion(text)
        
        return jsonify({'emotion': emotion})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_audio', methods=['POST'])
def predict_audio():
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        file = request.files['audio']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            print(f"\n{'='*60}")
            print(f"Processing audio file: {filename}")
            print(f"{'='*60}")
            
            features = extract_audio_features(filepath)
            
            if features is None:
                os.remove(filepath)
                return jsonify({'error': 'Could not extract features from audio'}), 400
            
            print(f"\n{'='*60}")
            print(f"MODEL PREDICTION FOR: {filename}")
            print(f"{'='*60}")
            
            prediction = audio_model.predict(features, verbose=0)
            
            print(f"\nEmotion Probabilities:")
            print(f"{'-'*40}")
            for idx in range(len(prediction[0])):
                emotion_name = label_encoder.inverse_transform([idx])[0]
                prob = prediction[0][idx]
                bar = '█' * int(prob * 50)
                print(f"{emotion_name:10s} | {bar} {prob*100:5.2f}%")
            
            predicted_label_idx = np.argmax(prediction, axis=1)[0]
            emotion = label_encoder.inverse_transform([predicted_label_idx])[0]
            
            print(f"\n{'='*60}")
            print(f"FINAL PREDICTION: {emotion.upper()}")
            print(f"{'='*60}\n")
            
            os.remove(filepath)
            
            return jsonify({'emotion': emotion})
        else:
            return jsonify({'error': 'Invalid file type. Please upload WAV, MP3, OGG, or FLAC'}), 400
            
    except Exception as e:
        print(f"Error in predict_audio: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/predict_video', methods=['POST'])
def predict_video():
    try:
        data = request.get_json()
        image_data = data.get('image', '')
        
        if not image_data:
            return jsonify({'error': 'No image provided'}), 400
        
        image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Convert frame to grayscale
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Convert grayscale frame to RGB format
        rgb_frame = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2RGB)
        
        # Detect faces in the frame
        faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        emotions = []
        
        for (x, y, w, h) in faces:
            face_roi = rgb_frame[y:y + h, x:x + w]
            
            try:
                result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
                
                # Determine the dominant emotion
                emotion = result[0]['dominant_emotion']
                
                emotions.append({
                    'emotion': emotion,
                    'box': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)}
                })
            except Exception as e:
                print(f"Error analyzing face: {str(e)}")
                continue
        
        return jsonify({'emotions': emotions})
        
    except Exception as e:
        print(f"Error in predict_video: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500
    
video_capture = None
video_active = False

def generate_frames():
    """Generate frames with emotion detection - exactly like your original code"""
    global video_capture, video_active
    
    while video_active:
        if video_capture is None:
            break
            
        # Capture frame-by-frame
        ret, frame = video_capture.read()
        
        if not ret:
            break
        
        # Convert frame to grayscale
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Convert grayscale frame to RGB format
        rgb_frame = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2RGB)
        
        # Detect faces in the frame
        faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        emotions_detected = []
        
        for (x, y, w, h) in faces:
            # Extract the face ROI (Region of Interest)
            face_roi = rgb_frame[y:y + h, x:x + w]
            
            try:
                result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
                
                emotion = result[0]['dominant_emotion']
                
                emotions_detected.append(emotion)
                
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(frame, emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            except Exception as e:
                print(f"Error analyzing face: {str(e)}")
                continue
        
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera', methods=['POST'])
def start_camera():
    """Start the camera capture"""
    global video_capture, video_active
    
    try:
        if video_capture is None:
            video_capture = cv2.VideoCapture(0)
            video_active = True
            return jsonify({'status': 'Camera started'})
        else:
            return jsonify({'status': 'Camera already running'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    """Stop the camera capture"""
    global video_capture, video_active
    
    try:
        video_active = False
        if video_capture is not None:
            video_capture.release()
            video_capture = None
        return jsonify({'status': 'Camera stopped'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500



if __name__ == '__main__':
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)