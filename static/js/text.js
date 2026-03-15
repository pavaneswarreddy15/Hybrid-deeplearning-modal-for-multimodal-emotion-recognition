async function analyzeText() {
    const textInput = document.getElementById('textInput').value.trim();
    const resultDiv = document.getElementById('result');
    const emotionResult = document.getElementById('emotionResult');
    const loading = document.getElementById('loading');
    const analyzeBtn = document.getElementById('analyzeBtn');
    
    if (!textInput) {
        alert('Please enter some text to analyze');
        return;
    }
    
   
    loading.classList.remove('hidden');
    resultDiv.classList.add('hidden');
    analyzeBtn.disabled = true;
    
    try {
        const response = await fetch('/predict_text', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ text: textInput })
        });
        
        const data = await response.json();
        
        if (data.error) {
            alert('Error: ' + data.error);
        } else {
            emotionResult.textContent = data.emotion;
            resultDiv.classList.remove('hidden');
        }
    } catch (error) {
        alert('Error analyzing text: ' + error.message);
    } finally {
        loading.classList.add('hidden');
        analyzeBtn.disabled = false;
    }
}

// Allow Enter key to submit (with Shift+Enter for new line)
document.getElementById('textInput').addEventListener('keydown', function(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        analyzeText();
    }
});