# Low-Resolution CCTV Face Enhancement

---

## Project Title

**Low-Resolution CCTV Face Enhancement**

Turn small and blurry CCTV face images into clear profile photos.

## Input

| Input Type | Description |
|------------|-------------|
| raw_faces/ | A folder with 50-100 JPEG face images |
| reference_identities/ | A folder with reference images for testing |

The face images are crops from CCTV footage.

---

## Output

| Output Type | Description |
|-------------|-------------|
| enhanced_faces/ | Folder with enhanced 240x240 JPEG images |
| enhancement_report.html | Side-by-side A/B comparison report |
| evaluation_metrics.json | Quality improvement metrics |

---

## Tools Used

This project uses only Python libraries. No deep learning is used.

| Library | Purpose |
|---------|---------|
| OpenCV (cv2) | Image processing and enhancement |
| NumPy | Array operations |
| Pillow (PIL) | Image loading and saving |
| scikit-image | Image quality metrics (SSIM) |
| face_recognition | Face detection and matching |
| DeepFace | Face recognition evaluation |

---

## 4 Stages of the Pipeline

The enhancement pipeline has 4 stages. Each stage makes the image better.

### Stage 1 - Denoising

**What it does:** Removes noise from the image.

**How it works:**
- Uses `cv2.fastNlMeansDenoisingColored`
- Parameters: h=8, hColor=8, template=7
- Makes the image cleaner by reducing random dots and grain

**Simple words:** Cleans up the image like removing static from a TV screen.

---

### Stage 2 - CLAHE (Contrast Enhancement)

**What it does:** Makes the image brighter and clearer.

**How it works:**
- Converts image to LAB color space
- Applies CLAHE on L (lightness) channel only
- Parameters: clipLimit=3.5, tileGridSize=(4,4)
- Converts back to BGR

**Simple words:** Like turning up the contrast on your phone to see better in the dark.

---

### Stage 3 - Multi-step Lanczos Upscaling

**What it does:** Makes small images bigger while keeping them sharp.

**How it works:**
- For faces under 64 pixels: use 2x upscale + sharpen + 2x upscale
- Uses Lanczos interpolation (cv2.INTER_LANCZOS4)
- Applies unsharp mask between upscale steps

**Simple words:** Like zooming in on a photo but keeping it clear instead of blurry.

---

### Stage 4 - Zone Sharpening

**What it does:** Makes important face parts sharper.

**How it works:**
- Detects eyes and nose region
- Applies stronger sharpening on eye+nose area
- Applies lighter sharpening on rest of face
- Uses unsharp masking technique
---

## Success Metrics

The project measures improvement in three ways:

| Metric | Description |
|--------|-------------|
| Recognition Accuracy | Compare face matching before vs after enhancement |
| Sharpness | Measure Laplacian variance (higher = sharper) |
| SSIM Gain | Structural Similarity Index improvement |
