import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


# ==========================================
# SETTINGS
# ==========================================

dataset_path = "data/color"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42


# ==========================================
# LOAD DATA
# ==========================================

print("Loading dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.30,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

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

print("\nClasses:")
for i, name in enumerate(class_names):
    print(i, ":", name)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

print("\nLoading MobileNetV2 model...")

model = tf.keras.models.load_model(
    "models/mobilenetv2_finetuned.keras"
)

print("Model loaded successfully!")


# ==========================================
# PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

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


y_true = np.array(y_true)
y_pred = np.array(y_pred)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\n==========================================")
print("CLASSIFICATION REPORT")
print("==========================================")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4
)

print(report)


# ==========================================
# SAVE REPORT
# ==========================================

os.makedirs("reports", exist_ok=True)

with open(
    "reports/classification_report.txt",
    "w"
) as f:

    f.write(
        "Plant Disease Classification Report\n"
    )

    f.write(
        "====================================\n\n"
    )

    f.write(report)


print(
    "\nClassification report saved to:"
)

print(
    "reports/classification_report.txt"
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    y_true,
    y_pred
)


plt.figure(figsize=(20, 18))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    xticks_rotation=90,
    cmap="Blues",
    ax=plt.gca(),
    colorbar=True
)

plt.title(
    "Plant Disease Classification - Confusion Matrix"
)

plt.tight_layout()


plt.savefig(
    "reports/confusion_matrix.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


print(
    "\nConfusion matrix saved to:"
)

print(
    "reports/confusion_matrix.png"
)


# ==========================================
# FINISHED
# ==========================================

print("\n==========================================")
print("EVALUATION COMPLETED SUCCESSFULLY")
print("==========================================")