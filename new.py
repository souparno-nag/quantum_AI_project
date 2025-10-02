import numpy as np
import os
import cv2
import time

# For Feature Extraction (Classical Part)
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

# For Dimensionality Reduction & SVM (Classical Part)
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

# For Quantum Components (Correct for qiskit v1.4.4 and qiskit-ml v0.8.4)
from qiskit.primitives import StateFidelity
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel

# For Visualization
import matplotlib.pyplot as plt
import seaborn as sns

print("All libraries imported successfully!")

# --- 1. CONFIGURATION ---
DATA_DIR = './data/classification/' 
N_CLASSES = 10 
N_SAMPLES_PER_CLASS = 50
IMG_SIZE = 32
PCA_COMPONENTS = 8 

# --- 2. DATA LOADING AND PREPARATION ---
def load_image_subset(data_dir, n_classes, samples_per_class, img_size):
    images, labels = [], []
    class_folders = sorted(os.listdir(os.path.join(data_dir, 'train')))[:n_classes]
    print(f"Loading {samples_per_class} images from each of the first {n_classes} classes...")
    for label, class_folder in enumerate(class_folders):
        class_path = os.path.join(data_dir, 'train', class_folder)
        image_files = os.listdir(class_path)[:samples_per_class]
        for img_file in image_files:
            img_path = os.path.join(class_path, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (img_size, img_size))
                images.append(img)
                labels.append(label)
    print(f"Loaded {len(images)} total images.")
    return np.array(images), np.array(labels)

# --- 3. FEATURE EXTRACTION ---
def extract_features(images):
    # The 'weights' parameter is the correct modern approach for torchvision
    model = models.resnet18(weights='IMAGENET1K_V1')
    model = torch.nn.Sequential(*(list(model.children())[:-1]))
    model.eval()
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    features = []
    print("Extracting features using ResNet-18...")
    with torch.no_grad():
        for img_array in images:
            img_pil = Image.fromarray(img_array)
            input_tensor = preprocess(img_pil)
            input_batch = input_tensor.unsqueeze(0)
            output = model(input_batch)
            features.append(torch.flatten(output).numpy())
    print(f"Feature extraction complete. Vector size: {len(features[0])}")
    return np.array(features)

# --- Main Execution Block ---
if __name__ == '__main__':
    # 1. LOAD DATA & SPLIT
    images, labels = load_image_subset(DATA_DIR, N_CLASSES, N_SAMPLES_PER_CLASS, IMG_SIZE)
    X_train, X_test, y_train, y_test = train_test_split(
        images, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"Data split: {len(X_train)} training images, {len(X_test)} testing images.")

    # 2. EXTRACT FEATURES
    features_train = extract_features(X_train)
    features_test = extract_features(X_test)
    
    # 3. DIMENSIONALITY REDUCTION WITH PCA
    print(f"Applying PCA to reduce dimensions to {PCA_COMPONENTS}...")
    pca = PCA(n_components=PCA_COMPONENTS)
    features_train_pca = pca.fit_transform(features_train)
    features_test_pca = pca.transform(features_test)
    print("PCA transformation complete.")

    # 4. QUANTUM KERNEL COMPUTATION
    print("Setting up Quantum Kernel...")
    feature_map = ZZFeatureMap(feature_dimension=PCA_COMPONENTS, reps=2, entanglement='linear')
    fidelity = StateFidelity()
    quantum_kernel = FidelityQuantumKernel(feature_map=feature_map, fidelity=fidelity)

    print("Computing Quantum Kernel Matrix for training data... (This may take a while)")
    start_time = time.time()
    kernel_matrix_train = quantum_kernel.evaluate(x_vec=features_train_pca)
    end_time = time.time()
    print(f"Training kernel matrix computed in {end_time - start_time:.2f} seconds.")

    print("Computing Quantum Kernel Matrix for testing data...")
    start_time = time.time()
    kernel_matrix_test = quantum_kernel.evaluate(x_vec=features_test_pca, y_vec=features_train_pca)
    end_time = time.time()
    print(f"Testing kernel matrix computed in {end_time - start_time:.2f} seconds.")

    # 5. TRAIN SVM CLASSIFIER WITH THE QUANTUM KERNEL
    print("Training SVM with the precomputed quantum kernel...")
    qsvm = SVC(kernel='precomputed')
    qsvm.fit(kernel_matrix_train, y_train)
    print("QSVM training complete.")
    
    # 6. PREDICTION AND EVALUATION
    print("Making predictions on the test set...")
    y_pred = qsvm.predict(kernel_matrix_test)
    
    print("\n--- QSVM Classification Report ---")
    print(classification_report(y_test, y_pred))
    
    print("Generating Confusion Matrix...")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(N_CLASSES), yticklabels=range(N_CLASSES))
    plt.title('QSVM Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()