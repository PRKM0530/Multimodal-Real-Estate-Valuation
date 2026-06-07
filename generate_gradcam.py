import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import load_model
import os

# Pick any valid satellite image to run Grad-CAM on
IMG_DIR = "satellite_images"
all_images = os.listdir(IMG_DIR)
if not all_images:
    raise ValueError("No images found in the satellite_images folder.")

IMG_PATH = os.path.join(IMG_DIR, all_images[0])
print(f"Generating Grad-CAM for: {IMG_PATH}")

# Load the trained hybrid model and extract its visual branch.
# The last conv layer of the ResNet50 backbone is used to produce the heatmap,
# which reflects what the actual fine-tuned model learned — not generic ImageNet weights.
hybrid_model = load_model("final_model.h5", compile=False)

# The ResNet50 backbone is the first input submodel in the hybrid architecture.
# We locate the last conv layer within it to get spatially resolved feature maps.
last_conv_layer_name = "conv5_block3_out"
last_conv_layer = hybrid_model.get_layer(last_conv_layer_name)

# Build a sub-model that maps image input to the last conv layer output
img_input = hybrid_model.inputs[0]
heatmap_model = tf.keras.models.Model(inputs=img_input, outputs=last_conv_layer.output)

# Load and preprocess the image
img_raw = cv2.imread(IMG_PATH)
if img_raw is None:
    raise ValueError(f"Could not load image at {IMG_PATH}")

img = cv2.resize(img_raw, (224, 224))
original_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

x = preprocess_input(img.astype('float32'))
x = np.expand_dims(x, axis=0)

# Generate the Grad-CAM heatmap
with tf.GradientTape() as tape:
    inputs = tf.cast(x, tf.float32)
    tape.watch(inputs)
    conv_outputs = heatmap_model(inputs)
    loss = tf.reduce_mean(conv_outputs)

grads = tape.gradient(loss, conv_outputs)
pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs[0]), axis=-1)

heatmap = np.maximum(heatmap, 0)
if np.max(heatmap) != 0:
    heatmap /= np.max(heatmap)

# Overlay heatmap on original image
heatmap_resized = cv2.resize(heatmap, (224, 224))
heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
superimposed = cv2.addWeighted(
    original_img, 0.6,
    cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB), 0.4,
    0
)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(original_img)
plt.title("Original Satellite Image")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(superimposed)
plt.title("Grad-CAM (Visual Attention)")
plt.axis('off')

save_path = 'grad_cam_analysis.png'
plt.savefig(save_path, dpi=300)
print(f"Saved to '{save_path}'")
