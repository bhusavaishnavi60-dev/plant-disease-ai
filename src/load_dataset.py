import tensorflow as tf

dataset_path = "data/color"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42


# -----------------------------
# 70% Training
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
# 30% Temporary Dataset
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
# Split temporary dataset
# 50% Validation + 50% Test
# -----------------------------

temp_batches = tf.data.experimental.cardinality(temp_ds)

validation_batches = temp_batches // 2

val_ds = temp_ds.take(validation_batches)

test_ds = temp_ds.skip(validation_batches)


# -----------------------------
# Display information
# -----------------------------

print("\nClasses:")
print(train_ds.class_names)

print("\nNumber of classes:")
print(len(train_ds.class_names))

print("\nDataset prepared successfully!")