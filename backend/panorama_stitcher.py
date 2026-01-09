import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog
from skimage import exposure

class PanoramaStitcher:
    def __init__(self, method='SIFT'):
        """
        Inisialisasi class untuk membuat panorama dengan berbagai metode feature extraction
        
        Parameters:
        -----------
        method : str
            Metode ekstraksi fitur: 'SIFT', 'ORB', 'AKAZE', 'BRISK', 'HOG'
        """
        self.method = method.upper()
        self.detector = None
        self.matcher = None
        
        # Inisialisasi detector berdasarkan metode yang dipilih
        if self.method == 'SIFT':
            self.detector = cv2.SIFT_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
            print(f"✓ Menggunakan SIFT (Scale-Invariant Feature Transform)")
            
        elif self.method == 'ORB':
            self.detector = cv2.ORB_create(nfeatures=2000)
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            print(f"✓ Menggunakan ORB (Oriented FAST and Rotated BRIEF)")
            
        elif self.method == 'AKAZE':
            self.detector = cv2.AKAZE_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            print(f"✓ Menggunakan AKAZE (Accelerated-KAZE)")
            
        elif self.method == 'BRISK':
            self.detector = cv2.BRISK_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            print(f"✓ Menggunakan BRISK (Binary Robust Invariant Scalable Keypoints)")
            
        elif self.method == 'HOG':
            print(f"✓ Menggunakan HOG (Histogram of Oriented Gradients)")
            print("  Note: HOG akan dikombinasikan dengan ORB untuk keypoint matching")
            self.detector = cv2.ORB_create(nfeatures=2000)
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            
        else:
            raise ValueError(f"Metode '{method}' tidak didukung. Pilih: SIFT, ORB, AKAZE, BRISK, HOG")
    
    def extract_hog_features(self, image):
        """Ekstraksi fitur menggunakan HOG"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Ekstraksi HOG features
        fd, hog_image = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                           cells_per_block=(2, 2), visualize=True, channel_axis=None)
        
        # Normalisasi untuk visualisasi
        hog_image_rescaled = exposure.rescale_intensity(hog_image, in_range=(0, 10))
        
        return fd, hog_image_rescaled
    
    def detect_and_describe(self, image):
        """Mendeteksi keypoints dan deskriptor dari gambar"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if self.method == 'HOG':
            # Untuk HOG, ekstrak fitur HOG terlebih dahulu
            hog_features, hog_image = self.extract_hog_features(image)
            
            # Gunakan ORB untuk mendapatkan keypoints
            kps, features = self.detector.detectAndCompute(gray, None)
            
            # Simpan HOG image untuk visualisasi
            self.last_hog_image = hog_image
        else:
            # Metode lainnya langsung detect dan compute
            kps, features = self.detector.detectAndCompute(gray, None)
        
        if features is None:
            return None, None
            
        # Konversi keypoints ke numpy array
        kps = np.float32([kp.pt for kp in kps])
        return kps, features
    
    def match_keypoints(self, kpsA, kpsB, featuresA, featuresB, ratio=0.75):
        """Mencocokkan keypoints antara dua gambar"""
        if featuresA is None or featuresB is None:
            print("  ✗ Gagal: Features tidak ditemukan")
            return None
            
        raw_matches = self.matcher.knnMatch(featuresA, featuresB, k=2)
        
        matches = []
        for m in raw_matches:
            if len(m) == 2 and m[0].distance < m[1].distance * ratio:
                matches.append((m[0].trainIdx, m[0].queryIdx))
        
        print(f"  ✓ Ditemukan {len(matches)} keypoint matches")
        
        if len(matches) > 4:
            ptsA = np.float32([kpsA[i] for (_, i) in matches])
            ptsB = np.float32([kpsB[i] for (i, _) in matches])
            return matches, ptsA, ptsB
        
        print(f"  ✗ Matches terlalu sedikit (minimal 4 diperlukan)")
        return None
    
    def find_homography(self, ptsA, ptsB):
        """Menghitung homography matrix menggunakan RANSAC"""
        H, status = cv2.findHomography(ptsA, ptsB, cv2.RANSAC, 4.0)
        print(f"  ✓ Homography matrix berhasil dihitung")
        return H, status
    
    def stitch_pair(self, imageA, imageB):
        """Menggabungkan dua gambar menjadi satu"""
        print("\n--- Memproses Pasangan Gambar ---")
        
        # Deteksi keypoints dan features
        print("1. Mendeteksi keypoints dan features...")
        kpsA, featuresA = self.detect_and_describe(imageA)
        kpsB, featuresB = self.detect_and_describe(imageB)
        
        if kpsA is None or kpsB is None:
            print("  ✗ Gagal mendeteksi features")
            return None
        
        print(f"  ✓ Image A: {len(kpsA)} keypoints")
        print(f"  ✓ Image B: {len(kpsB)} keypoints")
        
        # Match keypoints
        print("2. Mencocokkan keypoints...")
        M = self.match_keypoints(kpsA, kpsB, featuresA, featuresB)
        
        if M is None:
            print("  ✗ Tidak cukup keypoint matches ditemukan")
            return None
        
        matches, ptsA, ptsB = M
        
        # Hitung homography
        print("3. Menghitung homography...")
        H, status = self.find_homography(ptsA, ptsB)
        
        # Warp image A ke perspektif image B
        print("4. Melakukan warping dan blending...")
        width = imageA.shape[1] + imageB.shape[1]
        height = imageA.shape[0] + imageB.shape[0]
        
        result = cv2.warpPerspective(imageA, H, (width, height))
        result[0:imageB.shape[0], 0:imageB.shape[1]] = imageB
        
        print("  ✓ Stitching berhasil")
        return result
    
    def crop_black_borders(self, image):
        """Memotong border hitam dari hasil stitching"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(cnt)
            return image[y:y+h, x:x+w]
        
        return image
    
    def create_panorama(self, images):
        """Membuat panorama dari list gambar"""
        if len(images) < 2:
            print("✗ Minimal 2 gambar diperlukan!")
            return None
        
        print(f"\n{'='*60}")
        print(f"MEMBUAT PANORAMA DENGAN METODE: {self.method}")
        print(f"Jumlah gambar: {len(images)}")
        print(f"{'='*60}")
        
        # Mulai dengan gambar pertama
        result = images[0]
        
        # Stitch setiap gambar berikutnya
        for i in range(1, len(images)):
            print(f"\n[{i}/{len(images)-1}] Menggabungkan gambar {i+1}...")
            result = self.stitch_pair(result, images[i])
            
            if result is None:
                print(f"\n✗ Gagal menggabungkan gambar {i+1}")
                return None
        
        # Crop black borders
        print("\n5. Memotong border hitam...")
        result = self.crop_black_borders(result)
        print("  ✓ Cropping selesai")
        
        return result
    
    def visualize_features(self, image, save_path='features_visualization.jpg'):
        """Visualisasi fitur yang terdeteksi"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if self.method == 'HOG':
            _, hog_image = self.extract_hog_features(image)
            
            plt.figure(figsize=(12, 6))
            plt.subplot(121)
            plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            plt.title('Original Image')
            plt.axis('off')
            
            plt.subplot(122)
            plt.imshow(hog_image, cmap='gray')
            plt.title('HOG Features')
            plt.axis('off')
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Visualisasi HOG disimpan ke: {save_path}")
            
        else:
            kps, _ = self.detect_and_describe(image)
            kps_cv = [cv2.KeyPoint(x=pt[0], y=pt[1], size=1) for pt in kps]
            
            img_with_kps = cv2.drawKeypoints(image, kps_cv, None, 
                                            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
            
            plt.figure(figsize=(12, 8))
            plt.imshow(cv2.cvtColor(img_with_kps, cv2.COLOR_BGR2RGB))
            plt.title(f'{self.method} Keypoints Detected: {len(kps)}')
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Visualisasi keypoints disimpan ke: {save_path}")


def load_images(image_paths):
    """Load gambar dari list path"""
    images = []
    print("\nLoading gambar...")
    for i, path in enumerate(image_paths):
        img = cv2.imread(path)
        if img is None:
            print(f"  ✗ Gagal membaca: {path}")
            continue
        print(f"  ✓ [{i+1}] {path} ({img.shape[1]}x{img.shape[0]})")
        images.append(img)
    return images


def compare_methods(images):
    """Membandingkan beberapa metode feature extraction"""
    methods = ['SIFT', 'ORB', 'AKAZE']
    results = {}
    
    print("\n" + "="*60)
    print("PERBANDINGAN METODE FEATURE EXTRACTION")
    print("="*60)
    
    for method in methods:
        print(f"\n\nTesting {method}...")
        try:
            stitcher = PanoramaStitcher(method=method)
            result = stitcher.create_panorama(images.copy())
            
            if result is not None:
                results[method] = result
                output_path = f'panorama_{method.lower()}.jpg'
                cv2.imwrite(output_path, result)
                print(f"\n✓ {method} berhasil! Disimpan ke: {output_path}")
            else:
                print(f"\n✗ {method} gagal")
        except Exception as e:
            print(f"\n✗ {method} error: {str(e)}")
    
    return results


def main():
    """Fungsi utama untuk menjalankan program"""
    
    print("="*60)
    print("PROGRAM IMAGE STITCHING PANORAMA")
    print("dengan Multiple Feature Extraction Methods")
    print("="*60)
    
    # Path ke gambar-gambar yang akan digabung
    # Ganti dengan path gambar Anda (urutan dari kiri ke kanan)
    image_paths = [
        'image1.jpg',  # Gambar kiri
        'image2.jpg',  # Gambar tengah
        'image3.jpg'   # Gambar kanan
    ]
    
    # Load gambar
    images = load_images(image_paths)
    
    if len(images) < 2:
        print("\n✗ Error: Minimal 2 gambar valid diperlukan!")
        return
    
    # Resize gambar untuk performa lebih baik (opsional)
    max_width = 800
    resized_images = []
    print("\nResizing gambar...")
    for i, img in enumerate(images):
        h, w = img.shape[:2]
        if w > max_width:
            scale = max_width / w
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h))
            print(f"  ✓ [{i+1}] Resized ke {new_w}x{new_h}")
        resized_images.append(img)
    
    # Pilih metode (default: SIFT)
    # Opsi: 'SIFT', 'ORB', 'AKAZE', 'BRISK', 'HOG'
    selected_method = 'SIFT'
    
    print(f"\n{'='*60}")
    print(f"METODE YANG DIPILIH: {selected_method}")
    print(f"{'='*60}")
    
    # Buat stitcher dengan metode yang dipilih
    stitcher = PanoramaStitcher(method=selected_method)
    
    # Visualisasi fitur pada gambar pertama
    print("\nMemvisualisasikan fitur pada gambar pertama...")
    stitcher.visualize_features(resized_images[0], 
                                f'features_{selected_method.lower()}.jpg')
    
    # Buat panorama
    panorama = stitcher.create_panorama(resized_images)
    
    if panorama is not None:
        print(f"\n{'='*60}")
        print("✓ PANORAMA BERHASIL DIBUAT!")
        print(f"{'='*60}")
        
        # Simpan hasil
        output_path = f'panorama_{selected_method.lower()}_result.jpg'
        cv2.imwrite(output_path, panorama)
        print(f"\nHasil disimpan ke: {output_path}")
        print(f"Ukuran panorama: {panorama.shape[1]}x{panorama.shape[0]}")
        
        # Tampilkan hasil
        plt.figure(figsize=(20, 10))
        plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.title(f'Panorama Result - {selected_method}')
        plt.tight_layout()
        display_path = f'panorama_{selected_method.lower()}_display.jpg'
        plt.savefig(display_path, bbox_inches='tight', dpi=150)
        print(f"Preview disimpan ke: {display_path}")
        
        # Optional: Bandingkan dengan metode lain
        print("\n" + "="*60)
        compare = input("Ingin membandingkan dengan metode lain? (y/n): ")
        if compare.lower() == 'y':
            compare_methods(resized_images)
    else:
        print(f"\n{'='*60}")
        print("✗ GAGAL MEMBUAT PANORAMA")
        print(f"{'='*60}")
        print("\nTips:")
        print("- Pastikan gambar memiliki overlap 30-50%")
        print("- Coba metode feature extraction yang berbeda")
        print("- Periksa kualitas dan pencahayaan gambar")


if __name__ == "__main__":
    main()