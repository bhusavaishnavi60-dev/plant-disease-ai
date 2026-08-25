import matplotlib.pyplot as plt

# Results from our MobileNetV2 training
epochs = [1, 2, 3, 4, 5]

train_accuracy = [0.8339, 0.9152, 0.9227, 0.9281, 0.9322]
val_accuracy = [0.9237, 0.9295, 0.9397, 0.9350, 0.9473]

train_loss = [0.5961, 0.2731, 0.2391, 0.2174, 0.2070]
val_loss = [0.2647, 0.2239, 0.1900, 0.1945, 0.1629]

test_accuracy = 0.9469
test_loss = 0.1662


# ==========================================
# ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    train_accuracy,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    epochs,
    val_accuracy,
    marker="o",
    label="Validation Accuracy"
)

plt.title("MobileNetV2 Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.xticks(epochs)
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "models/accuracy_graph.png",
    dpi=150
)

plt.show()


# ==========================================
# LOSS GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    train_loss,
    marker="o",
    label="Training Loss"
)

plt.plot(
    epochs,
    val_loss,
    marker="o",
    label="Validation Loss"
)

plt.title("MobileNetV2 Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.xticks(epochs)
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "models/loss_graph.png",
    dpi=150
)

plt.show()


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(f"Training Accuracy : {train_accuracy[-1] * 100:.2f}%")
print(f"Validation Accuracy : {val_accuracy[-1] * 100:.2f}%")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")

print(f"\nTest Loss : {test_loss:.4f}")

print("\nPerformance graphs saved in models/")