let isRunning = false;
const videoStream = document.getElementById('videoStream');
const placeholder = document.getElementById('placeholder');
const status = document.getElementById('status');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');

async function startCamera() {
    try {
        status.innerHTML = '<p>Starting camera...</p>';
        
        const response = await fetch('/start_camera', {
            method: 'POST'
        });
        
        const data = await response.json();
        
        if (data.error) {
            alert('Error: ' + data.error);
            status.innerHTML = '<p>Error starting camera</p>';
            return;
        }
        
        // Show video stream
        placeholder.style.display = 'none';
        videoStream.style.display = 'block';
        videoStream.src = '/video_feed?' + new Date().getTime();
        
        isRunning = true;
        startBtn.disabled = true;
        stopBtn.disabled = false;
        status.innerHTML = '<p style="color: green;">Camera active - Real-time emotion detection running</p>';
        
    } catch (error) {
        alert('Error starting camera: ' + error.message);
        status.innerHTML = '<p>Error starting camera</p>';
    }
}

async function stopCamera() {
    try {
        status.innerHTML = '<p>Stopping camera...</p>';
        
        const response = await fetch('/stop_camera', {
            method: 'POST'
        });
        
        const data = await response.json();
        
        if (data.error) {
            alert('Error: ' + data.error);
            return;
        }
        
        // Hide video stream
        videoStream.style.display = 'none';
        videoStream.src = '';
        placeholder.style.display = 'flex';
        
        isRunning = false;
        startBtn.disabled = false;
        stopBtn.disabled = true;
        status.innerHTML = '<p>Camera stopped</p>';
        
    } catch (error) {
        alert('Error stopping camera: ' + error.message);
    }
}

window.addEventListener('beforeunload', () => {
    if (isRunning) {
        fetch('/stop_camera', { method: 'POST' });
    }
});