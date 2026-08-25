import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


# -----------------------------
# Settings
# -----------------------------

dataset_path = "data/color"
model_path = "models/baseline_cnn.keras"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42


# -----------------------------
# Load model
# -----------------------------

model = tf.keras.models.load_model(model_path)

print("Model loaded successfully!")


# -----------------------------
# Load dataset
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
# Create test dataset
# -----------------------------

total_batches = tf.data.experimental.cardinality(temp_ds)

validation_batches = total_batches // 2

test_ds = temp_ds.skip(validation_batches)

class_names = temp_ds.class_names

print("Number of classes:", len(class_names))


# -----------------------------
# Get predictions
# -----------------------------

y_true = []
y_pred = []

for images, labels in test_ds:

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)


# -----------------------------
# Classification Report
# -----------------------------

print("\n==============================")
print("CLASSIFICATION REPORT")
print("==============================")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0
    )
)


# -----------------------------
# Confusion Matrix
# -----------------------------

cm = confusion_matrix(
    y_true,
    y_pred
)

plt.figure(figsize=(18, 15))

sns.heatmap(
    cm,
    annot=False,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Plant Disease Classification - Confusion Matrix")

plt.xticks(
    rotation=90,
    fontsize=7
)

plt.yticks(
    rotation=0,
    fontsize=7
)

plt.tight_layout()

plt.savefig(
    "reports/confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nConfusion matrix saved to:")
print("reports/confusion_matrix.png")