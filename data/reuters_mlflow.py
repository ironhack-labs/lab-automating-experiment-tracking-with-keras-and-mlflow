
"""
Enhanced Keras Reuters MLP with MLflow tracking.

Implements:
- mlflow.tensorflow.autolog() BEFORE compile
- Manual logging of learning_rate and batch_size
- Manual logging of final test_loss and test_accuracy
- Adds an experiment tag: project=reuters_classification
- Wraps training in train_model() and an mlflow.start_run()
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.datasets import reuters
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation
from tensorflow.keras.preprocessing.text import Tokenizer

import mlflow
import mlflow.tensorflow

# -----------------------------
# Hyperparameters
# -----------------------------
max_words = 1000
batch_size = 32
epochs = 5
learning_rate = 1e-3  # new: explicitly controlled LR

def train_model():
    # Start an MLflow run (creates a new run in the active/Default experiment)
    with mlflow.start_run(run_name="reuters_mlp"):
        # Enable MLflow autologging for TensorFlow/Keras BEFORE model creation/compile
        mlflow.tensorflow.autolog(log_models=True, exclusive=False)

        # Helpful tag to identify this lab / project
        mlflow.set_tag("project", "reuters_classification")

        print('Loading data...')
        (x_train, y_train), (x_test, y_test) = reuters.load_data(num_words=max_words,
                                                                 test_split=0.2)
        print(len(x_train), 'train sequences')
        print(len(x_test), 'test sequences')

        num_classes = int(np.max(y_train) + 1)
        print(num_classes, 'classes')

        print('Vectorizing sequence data...')
        tokenizer = Tokenizer(num_words=max_words)
        x_train = tokenizer.sequences_to_matrix(x_train, mode='binary')
        x_test = tokenizer.sequences_to_matrix(x_test, mode='binary')
        print('x_train shape:', x_train.shape)
        print('x_test shape:', x_test.shape)

        print('Convert class vector to binary class matrix '
              '(for use with categorical_crossentropy)')
        y_train = keras.utils.to_categorical(y_train, num_classes)
        y_test = keras.utils.to_categorical(y_test, num_classes)
        print('y_train shape:', y_train.shape)
        print('y_test shape:', y_test.shape)

        # Manual param logging (Part B)
        mlflow.log_param("learning_rate", float(learning_rate))
        mlflow.log_param("batch_size", int(batch_size))

        print('Building model...')
        model = Sequential()
        model.add(Dense(512, input_shape=(max_words,)))
        model.add(Activation('relu'))
        model.add(Dropout(0.5))
        model.add(Dense(int(num_classes)))
        model.add(Activation('softmax'))

        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(loss='categorical_crossentropy',
                      optimizer=optimizer,
                      metrics=['accuracy'])

        history = model.fit(x_train, y_train,
                            batch_size=batch_size,
                            epochs=epochs,
                            verbose=1,
                            validation_split=0.1)

        score = model.evaluate(x_test, y_test,
                               batch_size=batch_size, verbose=1)
        test_loss = float(score[0])
        test_accuracy = float(score[1])

        print('Test score:', test_loss)
        print('Test accuracy:', test_accuracy)

        # Manual metric logging (Part B)
        mlflow.log_metric("test_loss", test_loss)
        mlflow.log_metric("test_accuracy", test_accuracy)

if __name__ == "__main__":
    train_model()
