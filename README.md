# Deepfake Detection: Explainable AI & Multi-Scenario Analysis (Deneme 7)

This repository contains the core pipeline and evaluation for **Deneme 7**, focusing on **Explainable AI (XAI)** principles. The objective was to systematically analyze *which visual regions* the deep learning model (EfficientNet-B0) relies on to detect deepfake manipulation. 

We evaluated the architecture across **4 distinct spatial input scenarios** using the FaceForensics++ dataset.

---

## ⚠️ Critical Engineering Assessment & Methodological Limitation

Before analyzing the results, a critical architectural inconsistency in this experiment must be highlighted:
* **The Flaw:** The model was trained using **Frame-based data loading**, but evaluated using a **Video-based hybrid approach (Majority Voting)**. 
* **The Impact:** This creates a structural mismatch between the loss function optimization during training and the macro-level inference logic during testing. 
* **The Resolution:** This discrepancy is fully acknowledged and serves as a technical bridge. The structural issue was systematically resolved in **Deneme 8** by migrating the entire ecosystem to a synchronized, end-to-end video-level processing pipeline.

---

## 📊 Experimental Setup: The 4 Input Scenarios

To investigate feature dependencies, the input data was modified into four structural variants:
1. **Full Frame (Tam Kare):** The entire original video frame without modifications.
2. **Face Crop (Yüz Kırpma):** Bounding boxes extracted via MTCNN to isolate facial features.
3. **Masked (Yüz Maskeleme):** The facial region is completely blacked out, forcing the model to look *only* at the background and blending artifacts.
4. **Blurred (Yüz Bulanıklaştırma):** Gaussian blur applied to the face to eliminate high-frequency facial texture while keeping low-frequency shapes.

---

## 📈 Final Performance & Visual Analytics

The visual output includes training loss loops, classification accuracy, and separate frame-vs-video confusion matrices for each scenario.

### 1. Full Frame Scenario (Tam Kare)
Evaluating the model's baseline when given access to the whole scene.
![Full Frame Results](Ekran%20Görüntüsü%20(1873).png)

### 2. Face Crop Scenario (Yüz Kırpma)
Isolating the facial region where most GAN/Diffusion manipulations are concentrated.
![Face Crop Results](Ekran%20Görüntüsü%20(1874).png)

### 3. Masked Scenario (Yüz Maskeleme)
Testing model behavior when the target manipulation zone is totally obscured.
![Masked Results](Ekran%20Görüntüsü%20(1875).png)

### 4. Blurred Scenario (Yüz Bulanıklaştırma)
Forcing the model to generalize based on contextual surroundings and edge discontinuities.
![Blurred Results](Ekran%20Görüntüsü%20(1876).png)

---

## 🛠️ Key Takeaways from the Architecture
* Models evaluated under the **Face Crop** scenario show high localization performance, validating that deepfake artifacts are overwhelmingly dense in intra-facial boundaries.
* The degradation in the **Masked** scenario metrics mathematically proves that the model is genuinely learning facial biological anomalies rather than overfitting to environmental backgrounds or camera-specific noise.
