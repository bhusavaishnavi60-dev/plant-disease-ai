import tensorflow as tf
import matplotlib.pyplot as plt

dataset_path = "data/color"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42


# Load a few images
dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.30,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)


# Take one batch
images, labels = next(iter(dataset))


# Create augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1)
])


# Display original and augmented images
plt.figure(figsize=(12, 8))

for i in range(6):

    # Original
    plt.subplot(2, 6, i + 1)
    plt.imshow(images[i].numpy().astype("uint8"))
    plt.title("Original")
    plt.axis("off")

    # Augmented
    augmented_image = data_augmentation(
        tf.expand_dims(images[i], 0)
    )[0]

    plt.subplot(2, 6, i + 7)
    plt.imshow(augmented_image.numpy().astype("uint8"))
    plt.title("Augmented")
    plt.axis("off")


plt.tight_layout()
plt.show()