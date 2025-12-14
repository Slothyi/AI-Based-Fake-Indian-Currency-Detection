#!/usr/bin/env python3
"""
train_currency_models_mobilenet.py

FAKE-vs-REAL classifier + DENOMINATION classifier
using MobileNetV2 (Transfer Learning) + SVM + RandomForest.

Backend-compatible model names saved:
- fake_real_cnn.h5
- fake_real_svm.pkl
- fake_real_rf.pkl
- denom_cnn.h5
- denom_svm.pkl
- denom_rf.pkl
"""

import os
import shutil
import argparse
import numpy as np
import random
from pathlib import Path
from collections import defaultdict

import joblib
import cv2

# sklearn
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

tf.get_logger().setLevel("ERROR")

# ----------------------------------------------------------
# Utility Functions
# ----------------------------------------------------------

def create_combined_copy(src_base, dst_base):
    """
    From:
        train/
          100/real, 100/fake
    To:
        dst_base/
          real/
          fake/
    """
    if os.path.exists(dst_base):
        shutil.rmtree(dst_base)
    os.makedirs(dst_base, exist_ok=True)

    for denom in os.listdir(src_base):
        denom_path = os.path.join(src_base, denom)
        if not os.path.isdir(denom_path):
            continue
        for cls in ("real", "fake"):
            src_folder = os.path.join(denom_path, cls)
            if not os.path.isdir(src_folder):
                continue

            dst_cls_folder = os.path.join(dst_base, cls)
            os.makedirs(dst_cls_folder, exist_ok=True)

            for fname in os.listdir(src_folder):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    src = os.path.join(src_folder, fname)
                    dst = os.path.join(dst_cls_folder, f"{denom}_{fname}")
                    shutil.copy2(src, dst)

def collect_paths_labels_from_dir(base_dir):
    paths = []
    labels = []
    for cls in os.listdir(base_dir):
        cls_path = os.path.join(base_dir, cls)
        if not os.path.isdir(cls_path):
            continue
        for f in os.listdir(cls_path):
            if f.lower().endswith(("jpg","jpeg","png")):
                paths.append(os.path.join(cls_path, f))
                labels.append(cls)
    return paths, labels

def extract_features(feature_model, paths, batch_size=32, image_size=(224,224)):
    """
    Extract bottleneck features using MobileNetV2.
    """
    all_feats = []
    for i in range(0, len(paths), batch_size):
        batch_paths = paths[i:i+batch_size]
        imgs = []
        for p in batch_paths:
            try:
                im = tf.keras.preprocessing.image.load_img(p, target_size=image_size)
                arr = tf.keras.preprocessing.image.img_to_array(im) / 255.0
                imgs.append(arr)
            except:
                continue
        
        if len(imgs) == 0:
            continue
        
        batch = np.stack(imgs, axis=0)
        feats = feature_model.predict(batch, verbose=0)
        all_feats.append(feats)

    if len(all_feats) == 0:
        return np.zeros((0, feature_model.output_shape[-1]))
    return np.vstack(all_feats)

# ----------------------------------------------------------
# Build MobileNetV2 Transfer-Learning Models
# ----------------------------------------------------------

def build_binary_mobilenet(image_size=(224,224), dropout=0.4):
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(*image_size,3), pooling="avg")
    base.trainable = False

    inputs = layers.Input(shape=(*image_size,3))
    x = base(inputs, training=False)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def build_multiclass_mobilenet(image_size=(224,224), classes=3, dropout=0.4):
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(*image_size,3), pooling="avg")
    base.trainable = False

    inputs = layers.Input(shape=(*image_size,3))
    x = base(inputs, training=False)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model

# ----------------------------------------------------------
# Main
# ----------------------------------------------------------

def main(args):

    DATASET_DIR = args.data_dir
    MODEL_DIR = args.model_dir
    EPOCHS = args.epochs
    BS = args.batch_size
    IMG_SIZE = (224,224)
    SEED = 42

    os.makedirs(MODEL_DIR, exist_ok=True)

    TRAIN_DIR = os.path.join(DATASET_DIR, "train")
    TEST_DIR  = os.path.join(DATASET_DIR, "test")

    print("Using dataset structure:")
    print("Train:", TRAIN_DIR)
    print("Test :", TEST_DIR)

    # -----------------------------------------
    # Create combined Fake-vs-Real folders
    # -----------------------------------------
    TMP_TRAIN = "tmp_data/train_combined"
    TMP_TEST  = "tmp_data/test_combined"

    print("\nPreparing Fake-vs-Real combined directories...")
    create_combined_copy(TRAIN_DIR, TMP_TRAIN)
    create_combined_copy(TEST_DIR, TMP_TEST)

    # -----------------------------------------
    # Fake-vs-Real Generators
    # -----------------------------------------
    aug_train = ImageDataGenerator(
        rescale=1./255,
        rotation_range=25,
        width_shift_range=0.12,
        height_shift_range=0.12,
        zoom_range=0.12,
        shear_range=0.12,
        brightness_range=(0.7,1.3),
        horizontal_flip=True
    )

    aug_val = ImageDataGenerator(rescale=1./255)

    train_gen = aug_train.flow_from_directory(
        TMP_TRAIN,
        target_size=IMG_SIZE,
        batch_size=BS,
        class_mode='binary',
        shuffle=True,
        seed=SEED
    )

    val_gen = aug_val.flow_from_directory(
        TMP_TEST,
        target_size=IMG_SIZE,
        batch_size=BS,
        class_mode='binary',
        shuffle=False
    )

    # Class weights to handle imbalance
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_gen.classes),
        y=train_gen.classes
    )
    cw_dict = {i:w for i,w in enumerate(class_weights)}
    print("\nClass weights:", cw_dict)

    # -----------------------------------------
    # Train Fake-vs-Real CNN (MobileNetV2)
    # -----------------------------------------
    print("\nBuilding Fake-vs-Real CNN (MobileNetV2)...")
    fr_model = build_binary_mobilenet(image_size=IMG_SIZE)

    ckpt = ModelCheckpoint(
        os.path.join(MODEL_DIR, "fake_real_cnn.h5"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
    es = EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True)
    rlp = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)

    print("\nTraining Fake-vs-Real CNN...")
    fr_model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        class_weight=cw_dict,
        callbacks=[ckpt, es, rlp]
    )

    print("\nSaved CNN model: fake_real_cnn.h5")

    # -----------------------------------------
    # Evaluate CNN Fake-vs-Real
    # -----------------------------------------
    val_gen.reset()
    y_true = val_gen.classes
    y_prob = fr_model.predict(val_gen, verbose=1)
    y_pred = (y_prob.flatten() >= 0.5).astype(int)

    print("\n--- Fake-vs-Real CNN Report ---")
    print(classification_report(y_true, y_pred))

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    # -----------------------------------------
    # Train SVM & RF (Fake-vs-Real)
    # -----------------------------------------
    print("\nExtracting MobileNetV2 features for SVM/RF...")
    mobnet_feat = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(*IMG_SIZE,3))

    fr_train_paths, fr_train_labels = collect_paths_labels_from_dir(TMP_TRAIN)
    fr_test_paths,  fr_test_labels  = collect_paths_labels_from_dir(TMP_TEST)

    label_map = train_gen.class_indices  # e.g {"fake":0, "real":1}
    y_train_svm = np.array([label_map[l] for l in fr_train_labels])
    y_test_svm  = np.array([label_map[l] for l in fr_test_labels])

    X_train_feat = extract_features(mobnet_feat, fr_train_paths, batch_size=BS, image_size=IMG_SIZE)
    X_test_feat  = extract_features(mobnet_feat, fr_test_paths,  batch_size=BS, image_size=IMG_SIZE)

    print("\nTraining Fake-vs-Real SVM and RandomForest...")
    svm_fr = SVC(probability=True)
    rf_fr  = RandomForestClassifier(n_estimators=200)

    svm_fr.fit(X_train_feat, y_train_svm)
    rf_fr.fit(X_train_feat, y_train_svm)

    joblib.dump(svm_fr, os.path.join(MODEL_DIR, "fake_real_svm.pkl"))
    joblib.dump(rf_fr, os.path.join(MODEL_DIR, "fake_real_rf.pkl"))

    print("Saved:", "fake_real_svm.pkl", "fake_real_rf.pkl")

    # -----------------------------------------
    # Denomination Classifier (3 classes)
    # -----------------------------------------
    print("\nPreparing Denomination data generators...")
    denom_train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.12,
        height_shift_range=0.12,
        zoom_range=0.12,
        brightness_range=(0.8,1.2),
        horizontal_flip=True
    ).flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BS,
        class_mode='categorical',
        shuffle=True
    )

    denom_val_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BS,
        class_mode='categorical',
        shuffle=False
    )

    print("\nBuilding Denomination CNN (MobileNetV2)...")
    denom_model = build_multiclass_mobilenet(image_size=IMG_SIZE, classes=3)

    denom_ckpt = ModelCheckpoint(
        os.path.join(MODEL_DIR, "denom_cnn.h5"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
    denom_es = EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True)

    print("\nTraining Denomination CNN...")
    denom_model.fit(
        denom_train_gen,
        validation_data=denom_val_gen,
        epochs=EPOCHS,
        callbacks=[denom_ckpt, denom_es, ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)]
    )

    print("\nSaved Denomination CNN: denom_cnn.h5")

    # Evaluate Denomination CNN
    denom_val_gen.reset()
    y_den_true = denom_val_gen.classes
    y_den_prob = denom_model.predict(denom_val_gen)
    y_den_pred = np.argmax(y_den_prob, axis=1)

    print("\n--- Denomination CNN Report ---")
    print(classification_report(y_den_true, y_den_pred))
    print("Confusion matrix:\n", confusion_matrix(y_den_true, y_den_pred))

    # -----------------------------------------
    # Train SVM & RF for Denomination
    # -----------------------------------------
    print("\nExtracting MobileNetV2 features for Denomination SVM/RF...")

    def collect_denom_paths(base_dir):
        paths, labels = [], []
        for denom in os.listdir(base_dir):
            denom_path = os.path.join(base_dir, denom)
            if not os.path.isdir(denom_path):
                continue
            for cls in ("real", "fake"):
                cls_path = os.path.join(denom_path, cls)
                if not os.path.isdir(cls_path):
                    continue
                for f in os.listdir(cls_path):
                    if f.lower().endswith(("jpg","jpeg","png")):
                        paths.append(os.path.join(cls_path, f))
                        labels.append(denom)
        return paths, labels

    X_train_dpaths, y_train_dlabels = collect_denom_paths(TRAIN_DIR)
    X_test_dpaths,  y_test_dlabels  = collect_denom_paths(TEST_DIR)

    denom_label_map = denom_train_gen.class_indices  # {"100":0, "200":1, "500":2}
    y_train_d = np.array([denom_label_map[l] for l in y_train_dlabels])
    y_test_d  = np.array([denom_label_map[l] for l in y_test_dlabels])

    X_train_dfeat = extract_features(mobnet_feat, X_train_dpaths, batch_size=BS, image_size=IMG_SIZE)
    X_test_dfeat  = extract_features(mobnet_feat, X_test_dpaths,  batch_size=BS, image_size=IMG_SIZE)

    print("\nTraining Denomination SVM & RandomForest...")
    svm_den = SVC(probability=True)
    rf_den  = RandomForestClassifier(n_estimators=200)

    svm_den.fit(X_train_dfeat, y_train_d)
    rf_den.fit(X_train_dfeat, y_train_d)

    joblib.dump(svm_den, os.path.join(MODEL_DIR, "denom_svm.pkl"))
    joblib.dump(rf_den, os.path.join(MODEL_DIR, "denom_rf.pkl"))

    print("Saved:", "denom_svm.pkl", "denom_rf.pkl")

    print("\nAll models trained and saved successfully!")

# --------------------------------------------------------------
# CLI
# --------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="dataset")
    parser.add_argument("--model_dir", type=str, default="models")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    main(args)
