import os
import tensorflow as tf


# ==========================================
# 1. SETTINGS
# ==========================================

dataset_path = "data/color"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

EPOCHS = 5


# ==========================================
# 2. LOAD TRAINING DATA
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
# 3. LOAD TEMPORARY 30%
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
# 4. SPLIT 30% INTO VALIDATION + TEST
# ==========================================

total_batches = tf.data.experimental.cardinality(temp_ds)

validation_batches = total_batches // 2

val_ds = temp_ds.take(validation_batches)

test_ds = temp_ds.skip(validation_batches)


# ==========================================
# 5. DATA AUGMENTATION
# ==========================================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1)
])


# ==========================================
# 6. CREATE CNN MODEL
# ==========================================

model = tf.keras.Sequential([

    # Input
    tf.keras.layers.Input(
        shape=(224, 224, 3)
    ),

    # Data augmentation
    data_augmentation,

    # Normalize pixels from 0-255 to 0-1
    tf.keras.layers.Rescaling(
        1.0 / 255
    ),

    # -------------------------
    # CNN Block 1
    # -------------------------

    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    # -------------------------
    # CNN Block 2
    # -------------------------

    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    # -------------------------
    # CNN Block 3
    # -------------------------

    tf.keras.layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    # -------------------------
    # Classification section
    # -------------------------

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    # Reduce overfitting
    tf.keras.layers.Dropout(0.5),

    # 38 disease classes
    tf.keras.layers.Dense(
        38,
        activation="softmax"
    )
])


# ==========================================
# 7. COMPILE MODEL
# ==========================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ==========================================
# 8. CREATE MODELS FOLDER
# ==========================================

os.makedirs("models", exist_ok=True)


# ==========================================
# 9. CALLBACKS
# ==========================================

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)


model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "models/baseline_cnn.keras",
    monitor="val_accuracy",
    save_best_only=True
)


# ==========================================
# 10. IMPROVE DATA LOADING SPEED
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)

val_ds = val_ds.prefetch(AUTOTUNE)

test_ds = test_ds.prefetch(AUTOTUNE)


# ==========================================
# 11. SHOW MODEL
# ==========================================

print("\n==============================")
print("CNN MODEL")
print("==============================")

model.summary()


# ==========================================
# 12. TRAIN MODEL
# ==========================================

print("\n==============================")
print("STARTING TRAINING")
print("==============================")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[
        early_stopping,
        model_checkpoint
    ]
)


# ==========================================
# 13. TEST MODEL
# ==========================================

print("\n==============================")
print("TESTING MODEL")
print("==============================")

test_loss, test_accuracy = model.evaluate(test_ds)

print("\nTest Loss:", test_loss)

print("Test Accuracy:", test_accuracy)