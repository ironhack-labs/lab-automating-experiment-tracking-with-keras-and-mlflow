import numpy as np
from tensorflow import keras
from tensorflow.keras.datasets import reuters
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation
from tensorflow.keras.preprocessing.text import Tokenizer
import mlflow
import mlflow.tensorflow

# mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("reuters_mlp")

max_words = 1200
batch_size = 40
epochs = 15
learning_rate = 0.01


def train_model():

    with mlflow.start_run():

        # Enable MLflow autologging
        mlflow.tensorflow.autolog()

        # Add experiment tag
        mlflow.set_tag("project", "reuters_classification")

        print('Loading data...')
        (x_train, y_train), (x_test, y_test) = reuters.load_data(
            num_words=max_words,
            test_split=0.2
        )

        print(len(x_train), 'train sequences')
        print(len(x_test), 'test sequences')

        # Manual parameter logging
        # mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("max_words", max_words)


        num_classes = np.max(y_train) + 1
        print(num_classes, 'classes')

        print('Vectorizing sequence data...')
        tokenizer = Tokenizer(num_words=max_words)
        x_train = tokenizer.sequences_to_matrix(x_train, mode='binary')
        x_test = tokenizer.sequences_to_matrix(x_test, mode='binary')

        print('x_train shape:', x_train.shape)
        print('x_test shape:', x_test.shape)

        print('Convert class vector to binary class matrix')
        y_train = keras.utils.to_categorical(y_train, num_classes)
        y_test = keras.utils.to_categorical(y_test, num_classes)

        print('Building model...')
        model = Sequential()
        model.add(Dense(512, input_shape=(max_words,)))
        model.add(Activation('relu'))
        model.add(Dropout(0.5))
        model.add(Dense(num_classes))
        model.add(Activation('softmax'))

        model.compile(
            loss='categorical_crossentropy',
            optimizer='adam',
            metrics=['accuracy']
        )

        history = model.fit(
            x_train,
            y_train,
            batch_size=batch_size,
            epochs=epochs,
            verbose=1,
            validation_split=0.1
        )

        score = model.evaluate(
            x_test,
            y_test,
            batch_size=batch_size,
            verbose=1
        )

        print('Test score:', score[0])
        print('Test accuracy:', score[1])

        # Manual metric logging
        mlflow.log_metric("test_loss", score[0])
        mlflow.log_metric("test_accuracy", score[1])


if __name__ == "__main__":
    train_model()