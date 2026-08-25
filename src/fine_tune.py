import tensorflow as tf
import os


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
# CLASS NAMES
# ==========================================

class_names = train_ds.class_names

print("\nNumber of classes:", len(class_names))


# ==========================================
# DATA PERFORMANCE
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)

val_ds = val_ds.prefetch(AUTOTUNE)

test_ds = test_ds.prefetch(AUTOTUNE)


# ==========================================
# LOAD TRAINED MOBILE NET MODEL
# ==========================================

print("\nLoading MobileNetV2 model...")

model = tf.keras.models.load_model(
    "models/mobilenetv2.keras"
)

print("MobileNetV2 loaded successfully!")


# ==========================================
# FIND MOBILE NET BASE MODEL
# ==========================================

base_model = None

for layer in model.layers:

    if isinstance(layer, tf.keras.Model):

        if "mobilenetv2" in layer.name.lower():

            base_model = layer

            break


if base_model is None:

    raise ValueError(
        "MobileNetV2 base model not found."
    )


print("Base model:", base_model.name)


# ==========================================
# UNFREEZE LAST 30 LAYERS
# ==========================================

base_model.trainable = True


for layer in base_model.layers[:-30]:

    layer.trainable = False


for layer in base_model.layers[-30:]:

    layer.trainable = True


print("\nLast 30 MobileNetV2 layers are trainable.")


# ==========================================
# COMPILE
# ==========================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)


# ==========================================
# CREATE MODELS FOLDER
# ==========================================

os.makedirs(
    "models",
    exist_ok=True
)


# ==========================================
# CALLBACKS
# ==========================================

early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_loss",

    patience=3,

    restore_best_weights=True
)


checkpoint = tf.keras.callbacks.ModelCheckpoint(

    "models/mobilenetv2_finetuned.keras",

    monitor="val_accuracy",

    save_best_only=True
)


# ==========================================
# TRAIN
# ==========================================

print("\n===================================")
print("STARTING FINE-TUNING")
print("===================================")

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
# TEST
# ==========================================

print("\n===================================")
print("FINAL TEST")
print("===================================")

test_loss, test_accuracy = model.evaluate(
    test_ds
)


print("\nTest Loss:", test_loss)

print("Test Accuracy:", test_accuracy)


print("\nFine-tuning completed!")

print(
    "Saved model: models/mobilenetv2_finetuned.keras"
)