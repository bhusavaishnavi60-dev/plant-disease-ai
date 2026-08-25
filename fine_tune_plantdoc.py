import os
import tensorflow as tf

from plantdoc_class_mapping import (
    class_names,
    plantdoc_to_model,
    model_index
)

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
# CREATE IMAGE DATASET WITH ORIGINAL 38 CLASS INDICES
# =========================================================

print("\n==============================")
print("LOADING PLANTDOC")
print("==============================")

image_paths = []
labels = []

for plantdoc_class, model_class in plantdoc_to_model.items():

    folder = os.path.join(
        DATASET_PATH,
        plantdoc_class
    )

    if not os.path.exists(folder):
        print("Missing folder:", folder)
        continue

    label = model_index[model_class]

    for filename in os.listdir(folder):

        if filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):

            image_paths.append(
                os.path.join(folder, filename)
            )

            labels.append(label)

print("\nTotal images:", len(image_paths))

print(
    "Number of labels:",
    len(labels)
)

# =========================================================
# CREATE TF DATASET
# =========================================================

path_ds = tf.data.Dataset.from_tensor_slices(
    image_paths
)

label_ds = tf.data.Dataset.from_tensor_slices(
    labels
)

dataset = tf.data.Dataset.zip(
    (path_ds, label_ds)
)

# =========================================================
# IMAGE LOADING
# =========================================================

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image = tf.image.resize(
        image,
        IMG_SIZE
    )

    image = tf.cast(
        image,
        tf.float32
    )

    return image, label


dataset = dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

# =========================================================
# SHUFFLE
# =========================================================

dataset = dataset.shuffle(
    len(image_paths),
    seed=SEED
)

# =========================================================
# TRAIN / VALIDATION SPLIT
# =========================================================

total_images = len(image_paths)

train_size = int(
    total_images * 0.80
)

train_ds = dataset.take(
    train_size
)

val_ds = dataset.skip(
    train_size
)

# =========================================================
# BATCH
# =========================================================

train_ds = train_ds.batch(
    BATCH_SIZE
)

val_ds = val_ds.batch(
    BATCH_SIZE
)

# =========================================================
# PREFETCH
# =========================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(
    AUTOTUNE
)

val_ds = val_ds.prefetch(
    AUTOTUNE
)

# =========================================================
# LOAD EXISTING MODEL
# =========================================================

print("\n==============================")
print("LOADING EXISTING MODEL")
print("==============================")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully!")

print(
    "Output classes:",
    model.output_shape[-1]
)

# =========================================================
# FREEZE MODEL
# =========================================================

model.trainable = False

# =========================================================
# FIND MOBILENETV2 BASE
# =========================================================

base_model = None

for layer in model.layers:

    if "mobilenetv2" in layer.name.lower():

        base_model = layer
        break

if base_model is None:

    raise ValueError(
        "MobileNetV2 base model not found."
    )

print(
    "Base model:",
    base_model.name
)

# =========================================================
# UNFREEZE LAST 30 LAYERS
# =========================================================

base_model.trainable = True

for layer in base_model.layers[:-30]:

    layer.trainable = False

# Keep BatchNormalization frozen

for layer in base_model.layers:

    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):

        layer.trainable = False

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
# TRAIN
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
# SAVE
# =========================================================

model.save(
    OUTPUT_PATH
)

print("\n==============================")
print("DONE")
print("==============================")

print(
    "New model saved at:",
    OUTPUT_PATH
)