import tensorflow as tf
import os

# =========================================================
# SETTINGS
# =========================================================

DATASET_PATH = "data/plantdoc_mapped"
MODEL_PATH = "models/mobilenetv2.keras"
OUTPUT_PATH = "models/mobilenetv2_plantdoc.keras"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 5
SEED = 42

# =========================================================
# LOAD DATASET
# =========================================================

print("\n==============================")
print("LOADING PLANTDOC DATASET")
print("==============================")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.20,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.20,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

print("\nPlantDoc classes:")
print(train_ds.class_names)

# =========================================================
# PERFORMANCE
# =========================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# =========================================================
# LOAD EXISTING MODEL
# =========================================================

print("\n==============================")
print("LOADING EXISTING MODEL")
print("==============================")

model = tf.keras.models.load_model(MODEL_PATH)

print("Existing model loaded successfully!")

# =========================================================
# FREEZE MOST LAYERS
# =========================================================

# Freeze everything first
model.trainable = False

# Find MobileNetV2 base model
base_model = None

for layer in model.layers:

    if isinstance(
        layer,
        tf.keras.applications.MobileNetV2
    ):
        base_model = layer
        break

# If the base model cannot be found,
# find it by name
if base_model is None:

    for layer in model.layers:

        if "mobilenetv2" in layer.name.lower():

            base_model = layer
            break

if base_model is None:

    print("Could not find MobileNetV2 base model.")
    print("Available layers:")

    for layer in model.layers:
        print(layer.name)

    raise ValueError(
        "MobileNetV2 base model not found."
    )

print("\nBase model found:", base_model.name)

# =========================================================
# UNFREEZE LAST FEW LAYERS
# =========================================================

base_model.trainable = True

# Freeze most MobileNetV2 layers
for layer in base_model.layers[:-30]:

    layer.trainable = False

# Keep BatchNormalization frozen
for layer in base_model.layers:

    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):

        layer.trainable = False

print(
    "\nTrainable layers:",
    sum(
        layer.trainable
        for layer in model.layers
    )
)

# =========================================================
# COMPILE
# =========================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# =========================================================
# CALLBACKS
# =========================================================

os.makedirs(
    "models",
    exist_ok=True
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    OUTPUT_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

# =========================================================
# FINE-TUNING
# =========================================================

print("\n==============================")
print("STARTING PLANTDOC FINE-TUNING")
print("==============================")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[
        checkpoint,
        early_stopping
    ]
)

# =========================================================
# SAVE MODEL
# =========================================================

model.save(
    OUTPUT_PATH
)

print("\n==============================")
print("FINE-TUNING COMPLETED")
print("==============================")

print(
    "Model saved to:",
    OUTPUT_PATH
)