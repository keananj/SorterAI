const previewBox = document.getElementById('preview-box');
const imagePreview = document.getElementById('image-preview');
const videoStream = document.getElementById('camera-stream');
const placeholder = document.getElementById('placeholder');
const fileInput = document.getElementById('file-input');
const captureBtn = document.getElementById('capture-btn');
const sortBtn = document.getElementById('sort-btn');
const resultArea = document.getElementById('result-area');

let currentFile = null;
let stream = null;

// 1. Handle File Upload Trigger
function triggerUpload() {
    stopCamera();
    fileInput.click();
}

// 2. Handle File Selection
function handleFileSelect(event) {
    const file = event.target.files[0];
    if (file) {
        currentFile = file;
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            imagePreview.style.display = 'block';
            videoStream.style.display = 'none';
            placeholder.style.display = 'none';
            resultArea.style.display = 'none';
        };
        reader.readAsDataURL(file);
    }
}

// 3. Start Camera
async function startCamera() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
        videoStream.srcObject = stream;
        videoStream.style.display = 'block';
        imagePreview.style.display = 'none';
        placeholder.style.display = 'none';
        resultArea.style.display = 'none';
        captureBtn.style.display = 'block';
    } catch (err) {
        alert("Error accessing camera: " + err);
        console.error(err);
    }
}

// 4. Stop Camera
function stopCamera() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
        videoStream.style.display = 'none';
        captureBtn.style.display = 'none';
    }
}

// 5. Capture Photo from Video Stream
function capturePhoto() {
    if (!stream) return;
    
    const canvas = document.createElement('canvas');
    canvas.width = videoStream.videoWidth;
    canvas.height = videoStream.videoHeight;
    canvas.getContext('2d').drawImage(videoStream, 0, 0);
    
    canvas.toBlob(blob => {
        currentFile = new File([blob], "capture.jpg", { type: "image/jpeg" });
        imagePreview.src = canvas.toDataURL('image/jpeg');
        imagePreview.style.display = 'block';
        stopCamera();
    }, 'image/jpeg');
}

// 6. Send Image to Python Backend
async function predictWaste() {
    if (!currentFile) {
        alert("Please upload or capture an image first!");
        return;
    }

    // Set Loading State
    sortBtn.disabled = true;
    sortBtn.innerHTML = '<div class="loader"></div> Sorting...';
    resultArea.style.display = 'none';

    const formData = new FormData();
    formData.append('file', currentFile);

    try {
        // NOTE: Ensure this URL matches your Flask app.py address
        const response = await fetch('http://127.0.0.1:5000/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.error) {
            alert(data.error);
        } else {
            document.getElementById('result-text').innerText = data.class;
            document.getElementById('confidence-text').innerText = data.confidence + "% Confidence";
            resultArea.style.display = 'block';
        }

    } catch (error) {
        console.error('Error:', error);
        alert("Failed to connect to SorterAI server. Is app.py running?");
    } finally {
        // Reset Button State
        sortBtn.disabled = false;
        sortBtn.innerText = 'Sort Waste';
    }
}