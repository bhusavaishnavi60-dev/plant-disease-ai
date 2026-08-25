import os
import tensorflow as tf


# ==========================================
# SETTINGS
# ==========================================

dataset_path = "data/color"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
EPOCHS = 10


# ==========================================
# LOAD TRAINING DATA
# ==========================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.30,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)


# ==========================================
# LOAD VALIDATION + TEST DATA
# ==========================================

temp_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.30,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)


# ==========================================
# SPLIT VALIDATION + TEST
# ==========================================

total_batches = tf.data.experimental.cardinality(temp_ds)

validation_batches = total_batches // 2

val_ds = temp_ds.take(validation_batches)

test_ds = temp_ds.skip(validation_batches)


# ==========================================
# DATA AUGMENTATION
# ==========================================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1)
])


# ==========================================
# PRETRAINED MODEL
# ==========================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)


# Freeze pretrained layers
base_model.trainable = False


# ==========================================
# BUILD MODEL
# ==========================================

inputs = tf.keras.Input(
    shape=(224, 224, 3)
)

x = data_augmentation(inputs)

x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(
    x,
    training=False
)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    38,
    activation="softmax"
)(x)

model = tf.keras.Model(
    inputs,
    outputs
)


# ==========================================
# COMPILE
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ==========================================
# CALLBACKS
# ==========================================

os.makedirs("models", exist_ok=True)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "models/mobilenetv2.keras",
    monitor="val_accuracy",
    save_best_only=True
)


# ==========================================
# DATA PERFORMANCE
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)


# ==========================================
# MODEL SUMMARY
# ==========================================

print("\n==============================")
print("TRANSFER LEARNING MODEL")
print("==============================")

model.summary()


# ==========================================
# TRAIN
# ==========================================

print("\n==============================")
print("STARTING TRANSFER LEARNING")
print("==============================")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[
        early_stopping,
        checkpoint
    ]
)

# ==========================================
# SAVE TRAINING HISTORY
# ==========================================

import json

with open("models/training_history.json", "w") as f:
    json.dump(history.history, f)

print("\nTraining history saved successfully!")


# ==========================================
# TEST
# ==========================================

print("\n==============================")
print("TESTING MODEL")
print("==============================")

test_loss, test_accuracy = model.evaluate(test_ds)

print("\nTest Loss:", test_loss)

print("Test Accuracy:", test_accuracy)