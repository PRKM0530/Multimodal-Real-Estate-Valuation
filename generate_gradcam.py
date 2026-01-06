import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.applications.resnet50 import preprocess_input, ResNet50
import os

# 1. CONFIG: Find a valid image
IMG_DIR = "satellite_images"
all_images = os.listdir(IMG_DIR)
if not all_images:
    raise ValueError("No images found in 'satellite_images' folder!")

# Pick the first image found to guarantee it works
IMG_PATH = os.path.join(IMG_DIR, all_images[0])
print(f"Generating Grad-CAM for: {IMG_PATH}")

# 2. Setup the Explainability Model (ResNet50)
# We use a fresh ResNet50 to simulate what the visual branch sees.
last_conv_layer_name = "conv5_block3_out"
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
last_conv_layer = base_model.get_layer(last_conv_layer_name)

# Create a model that maps Input -> Last Conv Layer Output
heatmap_model = tf.keras.models.Model([base_model.inputs], [last_conv_layer.output])

# 3. Load and Process Image
img_raw = cv2.imread(IMG_PATH)
if img_raw is None:
    raise ValueError(f"Could not load image at {IMG_PATH}")

img = cv2.resize(img_raw, (224, 224))
original_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Preprocess for ResNet
x = preprocess_input(img.astype('float32'))
x = np.expand_dims(x, axis=0)

# 4. Generate Heatmap
with tf.GradientTape() as tape:
    # Watch the input to calculate gradients
    inputs = tf.cast(x, tf.float32)
    tape.watch(inputs)
    
    # Get the feature map from the last conv layer
    conv_outputs = heatmap_model(inputs)
    
    # Calculate the mean activation (simulate 'importance')
    loss = tf.reduce_mean(conv_outputs)

# Get gradients of the loss with respect to the feature map
grads = tape.gradient(loss, conv_outputs)

# Global Average Pooling of gradients
pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

# Multiply feature map by pooled gradients (weighting)
# conv_outputs[0] is (7, 7, 2048), pooled_grads is (2048,)
heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs[0]), axis=-1)

# Apply ReLU (we only care about positive influence)
heatmap = np.maximum(heatmap, 0)

# Normalize heatmap between 0 and 1
if np.max(heatmap) != 0:
    heatmap /= np.max(heatmap)

# 5. Overlay Heatmap
heatmap = cv2.resize(heatmap, (224, 224))
heatmap = np.uint8(255 * heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

# Superimpose
superimposed_img = cv2.addWeighted(original_img, 0.6, cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB), 0.4, 0)

# 6. Save Result
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(original_img)
plt.title("Original Satellite Image")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(superimposed_img)
plt.title("Grad-CAM (Visual Attention)")
plt.axis('off')

save_path = 'grad_cam_analysis.png'
plt.savefig(save_path, dpi=300)
print(f"✅ Success! Saved '{save_path}'")