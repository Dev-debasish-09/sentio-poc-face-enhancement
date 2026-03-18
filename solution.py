import os
import json
import cv2
import numpy as np
from PIL import Image
from datetime import datetime

# Input and output folders
RAW_FACES_DIR = "raw_faces"
ENHANCED_FACES_DIR = "enhanced_faces"
REFERENCE_DIR = "reference_identities"
REPORT_FILE = "enhancement_report.html"
METRICS_FILE = "evaluation_metrics.json"

# Output image size
OUTPUT_SIZE = 240


def stage1_denoising(image):
    print("  Stage 1: Denoising...")
    denoised = cv2.fastNlMeansDenoisingColored(
        image,
        None,
        h=8,
        hColor=8,
        templateWindowSize=7,
        searchWindowSize=21
    )

    return denoised


def stage2_clahe(image):
    print("  Stage 2: CLAHE contrast enhancement...")
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(4, 4))
    l_channel = clahe.apply(l_channel)
    lab = cv2.merge([l_channel, a_channel, b_channel])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return enhanced


# ============================================
# STAGE 3: MULTI-STEP LANCZOS UPSCALING
# ============================================

def apply_unsharp_mask(image, sigma=1.0, strength=1.0):
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    sharpened = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
    return sharpened


def stage3_upscaling(image, original_size):
    print("  Stage 3: Upscaling...")

    h, w = image.shape[:2]
    target_size = OUTPUT_SIZE
    if original_size < 64:
        print(f"Multi-step upscaling for {original_size}px face...")

        # Step 1: 2x upscale
        new_size = (w * 2, h * 2)
        image = cv2.resize(image, new_size, interpolation=cv2.INTER_LANCZOS4)

        # Step 2: Apply unsharp mask
        image = apply_unsharp_mask(image, sigma=1.0, strength=0.5)

        # Step 3: Another 2x upscale if still too small
        h, w = image.shape[:2]
        if w < target_size or h < target_size:
            scale = target_size / max(w, h)
            new_size = (int(w * scale), int(h * scale))
            image = cv2.resize(image, new_size, interpolation=cv2.INTER_LANCZOS4)
    else:
        # For larger faces, just resize directly
        scale = target_size / max(w, h)
        new_size = (int(w * scale), int(h * scale))
        image = cv2.resize(image, new_size, interpolation=cv2.INTER_LANCZOS4)

    # Make sure output is exactly target_size x target_size
    h, w = image.shape[:2]
    if w != target_size or h != target_size:
        image = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)

    return image


def get_face_landmarks(image):
    """
    Detect face landmarks for zone sharpening.

    Uses simple face detection to estimate eye and nose regions.

    Parameters:
        image: Input image

    Returns:
        Face region coordinates or None
    """
    # Try to detect face using Haar Cascade
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Load face detector
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    if not os.path.exists(cascade_path):
        return None

    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    if len(faces) > 0:
        # Return first face
        return faces[0]

    return None

def stage4_zone_sharpening(image):
    print("  Stage 4: Zone sharpening...")

    image = image.astype(np.uint8)
    h, w = image.shape[:2]

    face_rect = get_face_landmarks(image)

    strong_sharp = apply_unsharp_mask(image, sigma=0.5, strength=1.5)
    light_sharp  = apply_unsharp_mask(image, sigma=1.0, strength=0.5)

    if face_rect is not None:
        fx, fy, fw, fh = face_rect

        mask = np.zeros((h, w), dtype=np.float32)

        center_x = fx + fw // 2
        center_y = fy + fh // 3
        radius_x = fw // 3
        radius_y = fh // 4

        cv2.ellipse(mask, (center_x, center_y), (radius_x, radius_y), 0, 0, 360, 1.0, -1)

        mask = cv2.GaussianBlur(mask, (21, 21), 0)
        mask_3ch = np.stack([mask, mask, mask], axis=2)

        result = strong_sharp * mask_3ch + light_sharp * (1 - mask_3ch)
        result = np.clip(result, 0, 255).astype(np.uint8)

    else:
        print("  No face detected, applying uniform sharpening...")
        result = apply_unsharp_mask(image, sigma=0.7, strength=1.0)

    return result


def enhance_face(image_path, output_path):

    print(f"\nProcessing: {image_path}")

    # Read image
    image = cv2.imread(image_path)
    if image is None:
        print(f"  Error: Cannot read image {image_path}")
        return None

    h, w = image.shape[:2]
    original_size = min(h, w)
    print(f"  Original size: {w}x{h}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    initial_sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Stage 1: Denoising
    image = stage1_denoising(image)

    # Stage 2: CLAHE
    image = stage2_clahe(image)

    # Stage 3: Upscaling
    image = stage3_upscaling(image, original_size)

    # Stage 4: Zone Sharpening
    image = stage4_zone_sharpening(image)

    # Calculate final sharpness
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    final_sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Save enhanced image
    cv2.imwrite(output_path, image)
    print(f"  Saved: {output_path}")

    # Return metrics
    return {
        "original_size": original_size,
        "initial_sharpness": float(initial_sharpness),
        "final_sharpness": float(final_sharpness),
        "sharpness_improvement": float(final_sharpness - initial_sharpness)
    }


def process_all_faces():
    """
    Process all faces in the raw_faces folder.
    """
    print("=" * 50)
    print("Low-Resolution CCTV Face Enhancement Pipeline")
    print("=" * 50)

    # Create output folder
    os.makedirs(ENHANCED_FACES_DIR, exist_ok=True)

    # Check input folder
    if not os.path.exists(RAW_FACES_DIR):
        print(f"Error: {RAW_FACES_DIR} folder not found!")
        print("Please create the folder and add face images.")
        return

    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for f in os.listdir(RAW_FACES_DIR):
        if os.path.splitext(f)[1].lower() in image_extensions:
            image_files.append(f)

    if len(image_files) == 0:
        print(f"No images found in {RAW_FACES_DIR}")
        return

    print(f"\nFound {len(image_files)} images to process")

    # Process each image
    all_metrics = {}
    for filename in image_files:
        input_path = os.path.join(RAW_FACES_DIR, filename)
        output_path = os.path.join(ENHANCED_FACES_DIR, filename)

        metrics = enhance_face(input_path, output_path)
        if metrics:
            all_metrics[filename] = metrics

    # Save metrics
    save_metrics(all_metrics)


    print("\n" + "=" * 50)
    print("Processing Complete!")
    print(f"Enhanced images: {ENHANCED_FACES_DIR}/")
    print(f"Metrics: {METRICS_FILE}")
    print("=" * 50)

def calculate_ssim(img1, img2):
    try:
        from skimage.metrics import structural_similarity

        # Convert to grayscale
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        # Resize to same size if needed
        if gray1.shape != gray2.shape:
            gray2 = cv2.resize(gray2, (gray1.shape[1], gray1.shape[0]))

        # Calculate SSIM
        ssim = structural_similarity(gray1, gray2)
        return ssim
    except:
        return 0.0


def save_metrics(all_metrics):
    # Calculate summary statistics
    total_images = len(all_metrics)

    if total_images > 0:
        avg_initial_sharpness = sum(m["initial_sharpness"] for m in all_metrics.values()) / total_images
        avg_final_sharpness = sum(m["final_sharpness"] for m in all_metrics.values()) / total_images
        avg_improvement = sum(m["sharpness_improvement"] for m in all_metrics.values()) / total_images
    else:
        avg_initial_sharpness = 0
        avg_final_sharpness = 0
        avg_improvement = 0

    # Create output structure (following integration contract)
    output = {
        "pipeline_info": {
            "name": "Low-Resolution CCTV Face Enhancement",
            "version": "1.0.0",
            "timestamp": datetime.now().isoformat(),
            "stages": ["denoising", "clahe", "upscaling", "zone_sharpening"]
        },
        "summary": {
            "total_images_processed": total_images,
            "average_initial_sharpness": round(avg_initial_sharpness, 2),
            "average_final_sharpness": round(avg_final_sharpness, 2),
            "average_sharpness_improvement": round(avg_improvement, 2),
            "improvement_percentage": round((avg_improvement / avg_initial_sharpness * 100) if avg_initial_sharpness > 0 else 0, 2)
        },
        "per_image_metrics": all_metrics
    }

    # Save to file
    with open(METRICS_FILE, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nMetrics saved to {METRICS_FILE}")




if __name__ == "__main__":
    process_all_faces()
