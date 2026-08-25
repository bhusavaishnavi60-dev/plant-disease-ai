import tensorflow as tf

dataset_path = "data/color"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42


# -----------------------------
# Load training data
# -----------------------------

train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.30,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)


# -----------------------------
# Load temporary 30%
# -----------------------------

temp_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.30,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)


# -----------------------------
# Split into validation + test
# -----------------------------

total_batches = tf.data.experimental.cardinality(temp_ds)

validation_batches = total_batches // 2

val_ds = temp_ds.take(validation_batches)
test_ds = temp_ds.skip(validation_batches)


# -----------------------------
# Data augmentation
# -----------------------------

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1)
])


# -----------------------------
# Normalization
# -----------------------------

normalization = tf.keras.layers.Rescaling(
    1.0 / 255
)


print("Number of classes:", len(train_ds.class_names))
print("Classes:", train_ds.class_names)

print("\nPreprocessing pipeline created successfully!")