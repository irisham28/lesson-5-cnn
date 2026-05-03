#importing libraries 
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical

#loading dataset
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

#filter the data to categorize vehicles(0,1,8,9) and animals (2,3,4,5,6,7) 
vehicle_classes = [0,1,8,9]
animal_classes = [2,3,4,5,6,7]

##create binary labels for vehicles (1) and animals (0)
y_train_binary = [(1 if labels in vehicle_classes else 0) for labels in y_train.flatten()]
y_test_binary = [( 1 if labels in vehicle_classes else 0) for labels in y_test.flatten()]

#create binary labels for vehicles (1) and animals (0)
y_train_binary = to_categorical(y_train_binary, 2)
y_test_binary  = to_categorical (y_test_binary, 2)

#normalize the image data
x_train, x_test = x_train/ 255.0, x_test/255.0

#define the CNN model
model = models.Sequential([
    layers.Conv2D(32,(3,3), activation = "relu", input_shape = (32,32,3)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation = "relu"),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64,(3,3), activation = "relu"),
    layers.Flatten(),
    layers.Dense(2, activation = "relu"),
    layers.Dense(2,acitvation = "softmax")
])

#compile the model
model.compile(optimizer = "adam", 
              loss = "categorical_crossentropy",
              metrics = ["accuracy"])


#train the model 
history = model.fit(x_train, y_train_binary, epochs = 10,
                    validation_data = (x_test, y_test_binary))

#evaluate the model on test data
test_loss, test_acc = model.evaluate(x_test, y_test_binary, verbose = 2)
print(f"\nTest accuracy: {test_acc:.4f}")

import numpy as np 
import matplotlib.pyplot as plt 

#get predictions on the test set
predictions = model.predict(x_test)

#define a function to display the result 
def display_prediction(index):
    plt.imshow(x_test[index])
    plt.axis("off")
    actual_label = "Vehicle" if np.argmax(y_test_binary[index]) == 1 else "Animal"
    predicted_label = "Vehicle" if np.argmax(predictions[index]) == 1 else "Animal"
    plt.title(f"Actual: {actual_label}, predicted: {predicted_label}")
    plt.show()

#display a few test images and there predictions 
for i in [0,10,20,25,50,100]:
    display_prediction(i)

#display a confusion matrix on the test dataset if CNN model 
    
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

#convert predictions into binary labels
predicted_classes = np.argmax(predictions, axis = 1)
actual_classes = np.argmax(y_test_binary, axis = 1)

#generate a confusion matrix 
cm = confusion_matrix(actual_classes, predicted_classes)
ConfusionMatrixDisplay(cm, display_labels=["Animal", "Vehicle"]).plot()
plt.show()






