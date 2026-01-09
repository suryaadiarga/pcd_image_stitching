const API_URL = 'http://localhost:5001/api';
let selectedFiles = [];

document.getElementById('fileInput').addEventListener('change', handleFileSelect);

function handleFileSelect(event) {
    const files = Array.from(event.target.files);
    
    if (files.length < 2) {
        showError('Minimal 2 gambar diperlukan!');
        return;
    }
    
    if (files.length > 5) {
        showError('Maksimal 5 gambar!');
        return;
    }
    
    selectedFiles = files;
    displayImagePreviews();
    
    document.getElementById('uploadArea').style.display = 'none';
    document.getElementById('previewArea').style.display = 'block';
    hideError();
}

function displayImagePreviews() {
    const imageGrid = document.getElementById('imageGrid');
    const imageCount = document.getElementById('imageCount');
    
    imageGrid.innerHTML = '';
    imageCount.textContent = selectedFiles.length;
    
    selectedFiles.forEach((file, index) => {
        const reader = new FileReader();
        reader.onload = (e) => {
            const imageItem = document.createElement('div');
            imageItem.className = 'image-item';
            imageItem.innerHTML = `
                <img src="${e.target.result}" alt="Preview ${index + 1}">
                <button class="remove-btn" onclick="removeImage(${index})">×</button>
                <div class="image-number">#${index + 1}</div>
            `;
            imageGrid.appendChild(imageItem);
        };
        reader.readAsDataURL(file);
    });
}

function removeImage(index) {
    selectedFiles.splice(index, 1);
    
    if (selectedFiles.length < 2) {
        resetUpload();
        return;
    }
    
    displayImagePreviews();
}

async function processImages() {
    const method = document.getElementById('method').value;
    const processBtn = document.getElementById('processBtn');
    
    processBtn.disabled = true;
    document.getElementById('previewArea').style.display = 'none';
    document.getElementById('progressArea').style.display = 'block';
    hideError();
    
    const formData = new FormData();
    selectedFiles.forEach(file => {
        formData.append('images', file);
    });
    formData.append('method', method);
    
    try {
        updateProgress('Mengirim gambar ke server...', 20);
        
        const response = await fetch(`${API_URL}/stitch`, {
            method: 'POST',
            body: formData
        });
        
        updateProgress('Memproses gambar...', 60);
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.error || 'Gagal membuat panorama');
        }
        
        updateProgress('Menyelesaikan...', 90);
        
        setTimeout(() => {
            displayResult(data);
        }, 500);
        
    } catch (error) {
        console.error('Error:', error);
        showError(error.message);
        document.getElementById('progressArea').style.display = 'none';
        document.getElementById('previewArea').style.display = 'block';
        processBtn.disabled = false;
    }
}

function updateProgress(text, percentage) {
    document.getElementById('progressText').textContent = text;
    document.getElementById('progressFill').style.width = percentage + '%';
}

function displayResult(data) {
    document.getElementById('progressArea').style.display = 'none';
    document.getElementById('resultArea').style.display = 'block';
    
    const resultImg = document.getElementById('resultImg');
    resultImg.src = `${API_URL}/download/${data.result_file}`;
    
    document.getElementById('resultDetails').textContent = 
        `Metode: ${data.method} | Ukuran: ${data.dimensions.width}x${data.dimensions.height}px`;
    
    document.getElementById('downloadBtn').onclick = () => {
        window.location.href = `${API_URL}/download/${data.result_file}`;
    };
}

function resetUpload() {
    selectedFiles = [];
    document.getElementById('fileInput').value = '';
    document.getElementById('uploadArea').style.display = 'block';
    document.getElementById('previewArea').style.display = 'none';
    document.getElementById('progressArea').style.display = 'none';
    document.getElementById('resultArea').style.display = 'none';
    document.getElementById('processBtn').disabled = false;
    hideError();
}

function showError(message) {
    document.getElementById('errorText').textContent = '❌ ' + message;
    document.getElementById('errorArea').style.display = 'block';
}

function hideError() {
    document.getElementById('errorArea').style.display = 'none';
}

// Check server health on load
window.addEventListener('load', async () => {
    try {
        const response = await fetch(`${API_URL}/health`);
        const data = await response.json();
        if (data.status === 'ok') {
            console.log('✓ Server connected');
        }
    } catch (error) {
        showError('Tidak dapat terhubung ke server. Pastikan backend sudah berjalan di http://localhost:5000');
    }
});