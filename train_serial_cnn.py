# train_serial_cnn.py
import os
import shutil
import numpy as np
import random
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

DATA_DIR = Path("dataset_chars")
SYNTH_DIR = DATA_DIR / "synthetic"
REAL_DIR = DATA_DIR / "real_labeled"
COMBINED = DATA_DIR / "combined"
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (32,32)
BATCH = 128
EPOCHS = 30

# Create combined directory
if COMBINED.exists():
    shutil.rmtree(COMBINED)
COMBINED.mkdir(parents=True, exist_ok=True)

# Copy synthetic and real labeled into combined
def copy_src(src_dir):
    if not src_dir.exists():
        return
    for label in os.listdir(src_dir):
        s = src_dir / label
        if not s.is_dir():
            continue
        d = COMBINED / label
        d.mkdir(parents=True, exist_ok=True)
        for f in os.listdir(s):
            if f.lower().endswith((".png",".jpg",".jpeg")):
                srcf = s / f
                dstf = d / f
                shutil.copy2(srcf, dstf)

copy_src(SYNTH_DIR)
copy_src(REAL_DIR)

# Sanity
classes = [d.name for d in COMBINED.iterdir() if d.is_dir()]
classes = sorted(classes)
num_classes = len(classes)
print("Classes:", classes)

# Create file lists
paths = []
labels = []
for cls in classes:
    folder = COMBINED / cls
    for f in os.listdir(folder):
        if f.lower().endswith((".png",".jpg",".jpeg")):
            paths.append(str(folder / f))
            labels.append(cls)

# Shuffle and split
c = list(zip(paths, labels))
random.Random(42).shuffle(c)
paths, labels = zip(*c)
paths = list(paths); labels = list(labels)

split = int(len(paths) * 0.85)
train_paths = paths[:split]; train_labels = labels[:split]
val_paths = paths[split:]; val_labels = labels[split:]

# map label->index
label_map = {lab:i for i,lab in enumerate(classes)}

def generator(paths_list, labels_list, batch_size=BATCH, img_size=IMG_SIZE):
    i = 0
    n = len(paths_list)
    while True:
        batch_paths = paths_list[i:i+batch_size]
        batch_labels = labels_list[i:i+batch_size]
        imgs = []
        labs = []
        for p,l in zip(batch_paths, batch_labels):
            img = tf.keras.preprocessing.image.load_img(p, target_size=img_size, color_mode="grayscale")
            arr = tf.keras.preprocessing.image.img_to_array(img) / 255.0
            imgs.append(arr)
            labs.append(label_map[l])
        if not imgs:
            yield np.zeros((1, img_size[0], img_size[1], 1)), tf.keras.utils.to_categorical([0], num_classes)
        X = np.stack(imgs, axis=0)
        y = tf.keras.utils.to_categorical(labs, num_classes)
        yield X, y
        i += batch_size
        if i >= n:
            i = 0

train_steps = max(1, len(train_paths) // BATCH)
val_steps = max(1, len(val_paths) // BATCH)
print("Train samples:", len(train_paths), "Val samples:", len(val_paths))

# Build small CNN
def build_char_cnn(input_shape=(32,32,1), num_classes=num_classes):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inp, out)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

model = build_char_cnn((IMG_SIZE[0], IMG_SIZE[1], 1), num_classes)
model.summary()

ckpt = ModelCheckpoint(str(MODEL_DIR / "serial_cnn.h5"), monitor='val_accuracy', save_best_only=True, verbose=1)
es = EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True)
rlp = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)

history = model.fit(
    generator(train_paths, train_labels, batch_size=BATCH),
    steps_per_epoch=train_steps,
    validation_data=generator(val_paths, val_labels, batch_size=BATCH),
    validation_steps=val_steps,
    epochs=EPOCHS,
    callbacks=[ckpt, es, rlp]
)

print("Training complete. Model saved to models/serial_cnn.h5")
