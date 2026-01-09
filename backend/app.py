from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from panorama_stitcher import PanoramaStitcher
import cv2
import os
import numpy as np
from werkzeug.utils import secure_filename
import time

app = Flask(__name__)
CORS(app)

# Konfigurasi
UPLOAD_FOLDER = 'uploads'
RESULT_FOLDER = 'results'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'ok', 'message': 'Server is running'})

@app.route('/api/stitch', methods=['POST'])
def stitch_images():
    try:
        # Cek apakah ada file yang diupload
        if 'images' not in request.files:
            return jsonify({'error': 'No images provided'}), 400
        
        files = request.files.getlist('images')
        method = request.form.get('method', 'SIFT').upper()
        
        if len(files) < 2:
            return jsonify({'error': 'Minimum 2 images required'}), 400
        
        if len(files) > 5:
            return jsonify({'error': 'Maximum 5 images allowed'}), 400
        
        # Validasi dan simpan file
        image_paths = []
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                timestamp = str(int(time.time()))
                unique_filename = f"{timestamp}_{filename}"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
                file.save(filepath)
                image_paths.append(filepath)
        
        if len(image_paths) < 2:
            return jsonify({'error': 'Invalid image files'}), 400
        
        # Load images
        images = []
        for path in image_paths:
            img = cv2.imread(path)
            if img is not None:
                # Resize untuk performa
                h, w = img.shape[:2]
                max_width = 800
                if w > max_width:
                    scale = max_width / w
                    new_w = int(w * scale)
                    new_h = int(h * scale)
                    img = cv2.resize(img, (new_w, new_h))
                images.append(img)
        
        # Proses stitching
        stitcher = PanoramaStitcher(method=method)
        panorama = stitcher.create_panorama(images)
        
        if panorama is None:
            # Cleanup uploaded files
            for path in image_paths:
                if os.path.exists(path):
                    os.remove(path)
            return jsonify({'error': 'Failed to create panorama. Check image overlap.'}), 500
        
        # Simpan hasil
        result_filename = f'panorama_{method.lower()}_{int(time.time())}.jpg'
        result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
        cv2.imwrite(result_path, panorama)
        
        # Cleanup uploaded files
        for path in image_paths:
            if os.path.exists(path):
                os.remove(path)
        
        return jsonify({
            'success': True,
            'message': 'Panorama created successfully',
            'result_file': result_filename,
            'method': method,
            'dimensions': {
                'width': panorama.shape[1],
                'height': panorama.shape[0]
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/download/<filename>', methods=['GET'])
def download_result(filename):
    try:
        filepath = os.path.join(app.config['RESULT_FOLDER'], filename)
        if os.path.exists(filepath):
            return send_file(filepath, mimetype='image/jpeg', as_attachment=True)
        return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/methods', methods=['GET'])
def get_methods():
    methods = [
        {
            'id': 'SIFT',
            'name': 'SIFT',
            'description': 'Scale-Invariant Feature Transform - Paling akurat',
            'speed': 'Lambat',
            'accuracy': 'Sangat Tinggi'
        },
        {
            'id': 'ORB',
            'name': 'ORB',
            'description': 'Oriented FAST and Rotated BRIEF - Paling cepat',
            'speed': 'Sangat Cepat',
            'accuracy': 'Bagus'
        },
        {
            'id': 'AKAZE',
            'name': 'AKAZE',
            'description': 'Accelerated-KAZE - Balance',
            'speed': 'Sedang',
            'accuracy': 'Tinggi'
        },
        {
            'id': 'BRISK',
            'name': 'BRISK',
            'description': 'Binary Robust Invariant Scalable Keypoints',
            'speed': 'Cepat',
            'accuracy': 'Bagus'
        }
    ]
    return jsonify({'methods': methods})

if __name__ == '__main__':
    print("🚀 Starting Panorama Stitching API Server...")
    print("📍 Server running on http://localhost:5000")
    print("📖 API Endpoints:")
    print("   - GET  /api/health")
    print("   - GET  /api/methods")
    print("   - POST /api/stitch")
    print("   - GET  /api/download/<filename>")
    app.run(debug=True, host='0.0.0.0', port=5001)