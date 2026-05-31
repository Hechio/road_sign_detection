import numpy as np
from matplotlib import pyplot as plt
import tensorflow as tf
from tensorflow.keras import models, layers

tf_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    directory= "Roadsign_dataset"
    ,seed= 41, shuffle=True,image_size=(256,256),batch_size=32
)

class_names = tf_dataset.class_names
num_classes = len(class_names)

print("class_name: " ,class_names)
print("number for classes: " ,num_classes)

plt.figure(figsize=(12,12))

for image_batch, labels_batch in tf_dataset.take(1):
    for i in range(12):
        ax = plt.subplot(3, 4, i +1)
        plt.imshow(image_batch[i].numpy().astype("uint8"))
        plt.title(class_names[labels_batch[i]])
        plt.axis("off")

# plt.show()

def tf_split_data(ds, train_split=0.8, val_split=0.1, test_split=0.1, shuffle=True, shuffle_size=1000):
    assert (train_split + test_split + val_split) == 1

    ds_size = len(ds)

    if shuffle:
        ds = ds.shuffle(shuffle_size, seed = 10)

    train_size = int(train_split * ds_size)
    val_size = int(val_split * ds_size)

    train_set = ds.take(train_size)
    rem = ds.skip(train_size)
    val_set = rem.take(val_size)
    test_set = rem.skip(val_size)

    return train_set, val_set,test_set

train_ds, val_ds, test_ds = tf_split_data(tf_dataset)

BATCH_SIZE = 32 #16,64
IMAGE_SIZE = 256 #512
CHANNELS = 3 #1 for a grayscale image and 3 for RGB.
EPOCHS = 3

train_ds = train_ds.cache().shuffle(1000).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.cache().shuffle(1000).prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.cache().shuffle(1000).prefetch(tf.data.AUTOTUNE)

resize_and_rescale = tf.keras.Sequential([
    layers.Resizing(IMAGE_SIZE, IMAGE_SIZE),
    layers.Rescaling(1./255),
])

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
])

# Apply data augmentation to the training set using map() and lambda
train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y))

# Use prefetch() to fetch data elements efficiently
train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

input_shape = (BATCH_SIZE, IMAGE_SIZE, IMAGE_SIZE, CHANNELS)
n_classes = 7


model = models.Sequential([
    resize_and_rescale,

    layers.Conv2D(filters=32,kernel_size=(3,3), activation = 'relu', input_shape= input_shape),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(filters=64,kernel_size=(3,3), activation = 'relu'),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(filters=64,kernel_size=(3,3), activation = 'relu'),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(filters=64,kernel_size=(3,3), activation = 'relu'),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(filters=64,kernel_size=(3,3), activation = 'relu'),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(filters=64,kernel_size=(3,3), activation = 'relu'),
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),

    layers.Dense(64,activation='relu'),

    layers.Dense(n_classes, activation='softmax')
])

model.build(input_shape = input_shape)

model.compile(
    optimizer = 'adam',
    loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics= ['accuracy']
)

history = model.fit(train_ds,batch_size=BATCH_SIZE,validation_data=val_ds,verbose=1,epochs=EPOCHS)

scores = model.evaluate(test_ds)

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']

plt.figure(figsize=(8, 8))
plt.subplot(1, 2, 1)
plt.plot(range(EPOCHS), acc, label='Training Accuracy')
plt.plot(range(EPOCHS), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(range(EPOCHS), loss, label='Training Loss')
plt.plot(range(EPOCHS), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')

plt.show()

def predict(model, img):
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)

    predictions = model.predict(img_array)

    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = round(100 * (np.max(predictions[0])), 2)
    return predicted_class, confidence

for images_batch, labels_batch in test_ds.take(1):

    first_image = images_batch[0].numpy().astype('uint8')
    first_label = labels_batch[0].numpy()

    print("first image to predict")
    plt.imshow(first_image)
    print("actual label:",class_names[first_label])

    batch_prediction = model.predict(images_batch)
    print("predicted label:",class_names[np.argmax(batch_prediction[0])])

# Test the Model on Multiple Images
plt.figure(figsize=(15, 15))

for images_batch, labels_batch in test_ds.take(1):
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images_batch[i].numpy().astype("uint8"))

        predicted_class, confidence = predict(model, images_batch[i].numpy())
        actual_class = class_names[labels_batch[i]]

        plt.title(f"Actual: {actual_class}\nPredicted: {predicted_class}\nConfidence: {confidence}%")
        plt.axis("off")

plt.show()

"""

To extend this project, consider integrating optical character recognition (OCR) technology to extract textual information from the detected road signs. Libraries like Tesseract in Python can facilitate the extraction of meaningful data, such as text on road signs or license plates, broadening the scope of the project’s utility.
Potential extensions

    License plate recognition: Integrate OCR techniques to extract license plate numbers from the detected regions. Explore Tesseract or other OCR libraries to implement this feature effectively.

    Real-time processing in videos: Extend the project by implementing real-time road sign recognition in video streams. This enhancement would involve adapting algorithms to process video frames in a continuous stream for live applications.

    Machine learning for enhanced accuracy: Consider incorporating machine learning techniques to improve the accuracy and robustness of road sign recognition.

Continued learning and exploration

This project serves as a foundation for a deeper exploration of computer vision and image processing. Consider exploring advanced topics like object detection, semantic segmentation, or even autonomous vehicle technology, which heavily relies on robust image processing algorithms for decision-making.

The successful completion of this project signifies a significant milestone in your journey into the exciting world of computer vision and image processing. Keep up the enthusiasm, and continue exploring new challenges and advancements in this dynamic field!
"""