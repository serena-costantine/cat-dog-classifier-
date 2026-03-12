import os
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array, ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.applications import MobileNetV2
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ----- Paths & Categories -----
dataset_path = 'dataset'
categories = ['cats', 'dogs']

# ----- Load & Preprocess Images -----
img_width, img_height = 64, 64
images = []
labels = []

for idx, category in enumerate(categories):
    folder = os.path.join(dataset_path, category)
    for file in os.listdir(folder):
        img_path = os.path.join(folder, file)
        img = load_img(img_path, target_size=(img_width, img_height))
        img_array = img_to_array(img) / 255.0
        images.append(img_array)
        labels.append(idx)

X = np.array(images)
y = to_categorical(labels)

# ----- Split Data into Train/Test -----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----- Data Augmentation -----
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode='nearest'
)
datagen.fit(X_train)

# ----- Build Model using MobileNetV2 -----
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(64,64,3))
x = GlobalAveragePooling2D()(base_model.output)
x = Dense(64, activation='relu')(x)
predictions = Dense(2, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Freeze the base model
for layer in base_model.layers:
    layer.trainable = False

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ----- Train the Model -----
model.fit(datagen.flow(X_train, y_train, batch_size=4),
          epochs=20,
          validation_data=(X_test, y_test))

# ----- Test the Model -----
test_img_path = os.path.join(dataset_path, 'cats', 'cat6.jpg')  # a new cat photo
true_label = "Cat"  # set the correct label

# Load & preprocess
test_img = load_img(test_img_path, target_size=(64,64))
test_array = img_to_array(test_img)/255.0
test_array = np.expand_dims(test_array, axis=0)

# Predict
prediction = model.predict(test_array)
pred_label = "Cat" if np.argmax(prediction)==0 else "Dog"
pred_probs = prediction[0]

# Print prediction probabilities
print("Prediction Probabilities:")
for i, prob in enumerate(pred_probs):
    print(f"{categories[i]}: {prob*100:.2f}%")

# Show correct or wrong
if pred_label == true_label:
    print(f"Prediction: {pred_label} ✅ Correct!")
else:
    print(f"Prediction: {pred_label} ❌ Wrong! True label was: {true_label}")

# ----- Show Image -----
plt.imshow(test_img)
plt.title(f"Prediction: {pred_label} | True: {true_label}")
plt.axis('off')
plt.show()
