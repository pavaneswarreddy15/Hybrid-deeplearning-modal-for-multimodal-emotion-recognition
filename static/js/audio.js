let selectedFile = null;
let mediaRecorder = null;
let audioChunks = [];
let recordedBlob = null;
let currentMode = "upload";
let recordingStartTime = null;
let recordingTimer = null;
let audioContext = null;
let mediaStream = null;

// Switch between upload and record modes
function switchMode(mode) {
  currentMode = mode;

  const uploadMode = document.getElementById("uploadMode");
  const recordMode = document.getElementById("recordMode");
  const uploadModeBtn = document.getElementById("uploadModeBtn");
  const recordModeBtn = document.getElementById("recordModeBtn");
  const resultDiv = document.getElementById("result");

  // Hide results when switching modes
  resultDiv.classList.add("hidden");

  if (mode === "upload") {
    uploadMode.style.display = "block";
    recordMode.style.display = "none";
    uploadModeBtn.classList.add("active");
    recordModeBtn.classList.remove("active");
  } else {
    uploadMode.style.display = "none";
    recordMode.style.display = "block";
    uploadModeBtn.classList.remove("active");
    recordModeBtn.classList.add("active");

    // Reset recording UI
    resetRecordingUI();
  }
}

// Upload mode functions
function handleFileSelect(event) {
  selectedFile = event.target.files[0];
  const analyzeBtn = document.getElementById("analyzeUploadBtn");
  const resultDiv = document.getElementById("result");

  // Hide previous results when new file is selected
  resultDiv.classList.add("hidden");

  if (selectedFile) {
    analyzeBtn.disabled = false;
  } else {
    analyzeBtn.disabled = true;
  }
}

async function analyzeAudio() {
  if (!selectedFile) {
    alert("Please select an audio file");
    return;
  }

  const resultDiv = document.getElementById("result");
  const emotionResult = document.getElementById("emotionResult");
  const loading = document.getElementById("loading");
  const analyzeBtn = document.getElementById("analyzeUploadBtn");
  const audioInput = document.getElementById("audioInput");

  // Show loading
  loading.classList.remove("hidden");
  resultDiv.classList.add("hidden");
  analyzeBtn.disabled = true;

  const formData = new FormData();
  formData.append("audio", selectedFile);

  try {
    const response = await fetch("/predict_audio", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (data.error) {
      alert("Error: " + data.error);
    } else {
      // Map short emotion labels to full names
      const emotionMap = {
        ang: "Angry",
        dis: "Disgust",
        fea: "Fear",
        hap: "Happy",
        neu: "Neutral",
        sad: "Sad",
        sur: "Surprise",
        angry: "Angry",
        disgust: "Disgust",
        fear: "Fear",
        happy: "Happy",
        joy: "Happy",
        neutral: "Neutral",
        sadness: "Sad",
        sad: "Sad",
        surprise: "Surprise",
      };

      const displayEmotion =
        emotionMap[data.emotion.toLowerCase()] || data.emotion;
      emotionResult.textContent = displayEmotion;
      resultDiv.classList.remove("hidden");
    }
  } catch (error) {
    alert("Error analyzing audio: " + error.message);
  } finally {
    loading.classList.add("hidden");
    analyzeBtn.disabled = false;

    // Reset the file input
    audioInput.value = "";
    selectedFile = null;
    analyzeBtn.disabled = true;
  }
}

// Recording mode functions
async function startRecording() {
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });

    // Use WebM format (most compatible)
    const options = { mimeType: "audio/webm" };
    mediaRecorder = new MediaRecorder(mediaStream, options);

    audioChunks = [];
    recordedBlob = null;

    mediaRecorder.ondataavailable = (event) => {
      if (event.data.size > 0) {
        audioChunks.push(event.data);
      }
    };

    mediaRecorder.onstop = async () => {
      const webmBlob = new Blob(audioChunks, { type: "audio/webm" });
      
      // Convert WebM to WAV using Web Audio API
      try {
        document.getElementById("recordingStatus").innerHTML =
          '<p style="color: blue;">Converting audio...</p>';
        
        recordedBlob = await convertWebMToWav(webmBlob);
        
        // Show playback with original WebM (for browser compatibility)
        const audioPlayback = document.getElementById("audioPlayback");
        audioPlayback.src = URL.createObjectURL(webmBlob);
        audioPlayback.style.display = "block";

        // Show analyze button
        document.getElementById("analyzeRecordBtn").style.display = "block";
        
        document.getElementById("recordingStatus").innerHTML =
          '<p style="color: green;">✓ Recording complete and converted to WAV</p>';
      } catch (error) {
        console.error("Conversion error:", error);
        document.getElementById("recordingStatus").innerHTML =
          '<p style="color: red;">Error converting audio. Please try again.</p>';
      }

      // Stop all tracks
      mediaStream.getTracks().forEach((track) => track.stop());
    };

    mediaRecorder.start();
    recordingStartTime = Date.now();

    // Update UI
    document.getElementById("startRecordBtn").disabled = true;
    document.getElementById("stopRecordBtn").disabled = false;
    document.getElementById("audioPlayback").style.display = "none";
    document.getElementById("analyzeRecordBtn").style.display = "none";

    // Start timer
    updateRecordingTimer();
    recordingTimer = setInterval(updateRecordingTimer, 1000);
  } catch (error) {
    alert("Error accessing microphone: " + error.message);
  }
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.stop();

    // Stop timer
    if (recordingTimer) {
      clearInterval(recordingTimer);
      recordingTimer = null;
    }

    // Update UI
    document.getElementById("startRecordBtn").disabled = false;
    document.getElementById("stopRecordBtn").disabled = true;
  }
}

function updateRecordingTimer() {
  const elapsed = Math.floor((Date.now() - recordingStartTime) / 1000);
  const minutes = Math.floor(elapsed / 60);
  const seconds = elapsed % 60;
  const timeStr = `${minutes}:${seconds.toString().padStart(2, "0")}`;

  document.getElementById(
    "recordingStatus"
  ).innerHTML = `<p style="color: red;">🔴 Recording... ${timeStr}</p>`;
}

// Convert WebM blob to WAV blob using Web Audio API
async function convertWebMToWav(webmBlob) {
  // Create audio context
  const audioContext = new (window.AudioContext || window.webkitAudioContext)({
    sampleRate: 16000 // Match your model's sample rate
  });

  // Read the WebM blob as array buffer
  const arrayBuffer = await webmBlob.arrayBuffer();

  // Decode the audio
  const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);

  // Convert to WAV
  const wavBlob = audioBufferToWav(audioBuffer);

  return wavBlob;
}

// Convert AudioBuffer to WAV Blob
function audioBufferToWav(audioBuffer) {
  const numberOfChannels = 1; // Mono
  const sampleRate = audioBuffer.sampleRate;
  const format = 1; // PCM
  const bitDepth = 16;

  // Get audio data from first channel (mono)
  const audioData = audioBuffer.getChannelData(0);
  const samples = audioData.length;

  // Create WAV file buffer
  const buffer = new ArrayBuffer(44 + samples * 2);
  const view = new DataView(buffer);

  // Write WAV header
  writeString(view, 0, "RIFF");
  view.setUint32(4, 36 + samples * 2, true);
  writeString(view, 8, "WAVE");
  writeString(view, 12, "fmt ");
  view.setUint32(16, 16, true); // Subchunk1Size
  view.setUint16(20, format, true);
  view.setUint16(22, numberOfChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numberOfChannels * bitDepth / 8, true);
  view.setUint16(32, numberOfChannels * bitDepth / 8, true);
  view.setUint16(34, bitDepth, true);
  writeString(view, 36, "data");
  view.setUint32(40, samples * 2, true);

  // Write audio data
  let offset = 44;
  for (let i = 0; i < samples; i++) {
    const sample = Math.max(-1, Math.min(1, audioData[i]));
    view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7FFF, true);
    offset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

function writeString(view, offset, string) {
  for (let i = 0; i < string.length; i++) {
    view.setUint8(offset + i, string.charCodeAt(i));
  }
}

async function analyzeRecordedAudio() {
  if (!recordedBlob) {
    alert("No recording available");
    return;
  }

  const resultDiv = document.getElementById("result");
  const emotionResult = document.getElementById("emotionResult");
  const loading = document.getElementById("loading");
  const analyzeBtn = document.getElementById("analyzeRecordBtn");

  // Show loading
  loading.classList.remove("hidden");
  resultDiv.classList.add("hidden");
  analyzeBtn.disabled = true;

  // Create WAV file from blob
  const audioFile = new File([recordedBlob], "recording.wav", {
    type: "audio/wav",
  });

  const formData = new FormData();
  formData.append("audio", audioFile);

  try {
    const response = await fetch("/predict_audio", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (data.error) {
      alert("Error: " + data.error);
    } else {
      // Map short emotion labels to full names
      const emotionMap = {
        ang: "Angry",
        dis: "Disgust",
        fea: "Fear",
        hap: "Happy",
        neu: "Neutral",
        sad: "Sad",
        sur: "Surprise",
        angry: "Angry",
        disgust: "Disgust",
        fear: "Fear",
        happy: "Happy",
        joy: "Happy",
        neutral: "Neutral",
        sadness: "Sad",
        sad: "Sad",
        surprise: "Surprise",
      };

      const displayEmotion =
        emotionMap[data.emotion.toLowerCase()] || data.emotion;
      emotionResult.textContent = displayEmotion;
      resultDiv.classList.remove("hidden");
    }
  } catch (error) {
    alert("Error analyzing audio: " + error.message);
  } finally {
    loading.classList.add("hidden");
    analyzeBtn.disabled = false;
  }
}

function resetRecordingUI() {
  document.getElementById("startRecordBtn").disabled = false;
  document.getElementById("stopRecordBtn").disabled = true;
  document.getElementById("audioPlayback").style.display = "none";
  document.getElementById("analyzeRecordBtn").style.display = "none";
  document.getElementById("recordingStatus").innerHTML = "";

  if (recordingTimer) {
    clearInterval(recordingTimer);
    recordingTimer = null;
  }

  recordedBlob = null;
  audioChunks = [];
}