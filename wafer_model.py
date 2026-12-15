import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


def build_model(num_classes=9, img_size=64, use_gap=False):
    model = keras.Sequential()
    model.add(layers.Input(shape=(img_size, img_size, 3)))

    model.add(layers.Conv2D(32, 3, padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D())

    model.add(layers.Conv2D(64, 3, padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D())

    model.add(layers.Conv2D(128, 3, padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D())

    if use_gap:
        model.add(layers.GlobalAveragePooling2D())
    else:
        model.add(layers.Flatten())
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def make_class_weights(y, num_classes=9):
    weights = {}
    total = len(y)
    for c in range(num_classes):
        count = (y == c).sum()
        weights[c] = total / (num_classes * count)
    return weights


def augment_maps(x):
    # x has shape (n, 64, 64) with values 0, 1, 2
    out = np.zeros_like(x)
    for i in range(len(x)):
        m = x[i]
        if np.random.rand() < 0.5:
            m = np.fliplr(m)
        if np.random.rand() < 0.5:
            m = np.flipud(m)
        m = np.rot90(m, np.random.randint(0, 4))
        out[i] = m
    return out
