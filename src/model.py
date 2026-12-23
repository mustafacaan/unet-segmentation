"""Compact U-Net from the lab handout (32-64-128-256-512 filters, 128x128x3 input)."""
import tensorflow as tf
from tensorflow.keras import Model, layers


def conv_block(x, filters):
    """Two 3x3 convolutions with ReLU activation."""
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu",
                          kernel_initializer="he_normal")(x)
    return x


def build_unet(input_shape=(128, 128, 3), filters=(32, 64, 128, 256, 512)):
    inputs = layers.Input(shape=input_shape)
    x, skips = inputs, []

    # Encoder: features + downsampling
    for f in filters[:-1]:
        x = conv_block(x, f)
        skips.append(x)
        x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    x = conv_block(x, filters[-1])  # bottleneck

    # Decoder: upsample and join the encoder features of the same resolution
    for f, skip in zip(reversed(filters[:-1]), reversed(skips)):
        x = layers.Conv2DTranspose(f, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, skip])
        x = conv_block(x, f)

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return Model(inputs, outputs, name="U-Net")


def dice_loss(y_true, y_pred, eps=1.0):
    y_true = tf.cast(y_true, y_pred.dtype)
    inter = tf.reduce_sum(y_true * y_pred)
    return 1.0 - (2.0 * inter + eps) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + eps)


def bce_dice_loss(y_true, y_pred):
    """Binary cross-entropy + Dice loss (Dice helps when the foreground is small)."""
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    return bce + dice_loss(y_true, y_pred)
