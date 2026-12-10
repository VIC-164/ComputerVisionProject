"""SUIM-Net (Islam et al., IROS 2020) ported to tf.keras (TensorFlow 2.x).

The layer graph matches models/suim_net.py in https://github.com/xahidbuffon/SUIM
(MIT License, (c) 2020 Md Jahidul Islam) layer for layer, so the authors'
pretrained .hdf5 checkpoints (suimnet_vgg5.hdf5, suimnet_rsb5.hdf5) load directly.
Only the imports and the Model(...) call were updated for Keras 2.x in TF 2.
"""
import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.layers import (Activation, BatchNormalization, Concatenate, Conv2D, Lambda,
                                     MaxPooling2D, UpSampling2D, ZeroPadding2D, add)

INPUT_SIZES = {"VGG": (320, 256), "RSB": (320, 240)}       # (width, height)
CKPT_NAMES = {"VGG": "suimnet_vgg5.hdf5", "RSB": "suimnet_rsb5.hdf5"}


def RSB(input_tensor, kernel_size, filters, strides=1, skip=True):
    f1, f2, f3, f4 = filters
    x = Conv2D(f1, (1, 1), strides=strides)(input_tensor)
    x = BatchNormalization(momentum=0.8)(x)
    x = Activation("relu")(x)
    x = Conv2D(f2, kernel_size, padding="same")(x)
    x = BatchNormalization(momentum=0.8)(x)
    x = Activation("relu")(x)
    x = Conv2D(f3, (1, 1))(x)
    x = BatchNormalization(momentum=0.8)(x)
    if skip:
        shortcut = input_tensor
    else:
        shortcut = Conv2D(f4, (1, 1), strides=strides)(input_tensor)
        shortcut = BatchNormalization(momentum=0.8)(shortcut)
    x = add([x, shortcut])
    x = Activation("relu")(x)
    return x


def encoder_rsb(im_h, im_w):
    img_input = Input(shape=(im_h, im_w, 3))
    x = Conv2D(64, (5, 5), strides=1)(img_input)
    enc_1 = x
    x = BatchNormalization(momentum=0.8)(x)
    x = Activation("relu")(x)
    x = MaxPooling2D((3, 3), strides=2)(x)
    x = RSB(x, 3, [64, 64, 128, 128], strides=2, skip=False)
    x = RSB(x, 3, [64, 64, 128, 128], skip=True)
    x = RSB(x, 3, [64, 64, 128, 128], skip=True)
    enc_2 = x
    x = RSB(x, 3, [128, 128, 256, 256], strides=2, skip=False)
    x = RSB(x, 3, [128, 128, 256, 256], skip=True)
    x = RSB(x, 3, [128, 128, 256, 256], skip=True)
    x = RSB(x, 3, [128, 128, 256, 256], skip=True)
    enc_3 = x
    return img_input, [enc_1, enc_2, enc_3]


def decoder_rsb(enc_inputs, n_classes):
    def concat_skip(layer_input, skip_input, filters, f_size=3):
        u = Conv2D(filters, kernel_size=f_size, strides=1, padding="same", activation="relu")(layer_input)
        u = BatchNormalization(momentum=0.8)(u)
        return Concatenate()([u, skip_input])

    enc_1, enc_2, enc_3 = enc_inputs
    dec_1 = Conv2D(256, (3, 3), padding="same")(enc_3)
    dec_1 = BatchNormalization(momentum=0.8)(dec_1)
    dec_1 = UpSampling2D(size=2)(dec_1)
    dec_1 = Lambda(lambda x: x[:, :-2, :-2, :])(dec_1)
    dec_1 = ZeroPadding2D((1, 1))(dec_1)
    enc_2 = Lambda(lambda x: x[:, :-1, :-1, :])(enc_2)
    enc_2 = ZeroPadding2D((1, 1))(enc_2)
    dec_1s = concat_skip(enc_2, dec_1, 256)
    dec_2 = Conv2D(256, (3, 3), strides=1, padding="same")(dec_1s)
    dec_2 = BatchNormalization(momentum=0.8)(dec_2)
    dec_2 = UpSampling2D(size=2)(dec_2)
    dec_2s = Conv2D(128, (3, 3), strides=1, padding="same")(dec_2)
    dec_2s = BatchNormalization(momentum=0.8)(dec_2s)
    dec_2s = UpSampling2D(size=2)(dec_2s)
    enc_1 = ZeroPadding2D((2, 2))(enc_1)
    dec_2s = concat_skip(enc_1, dec_2s, 128)
    dec_3 = Conv2D(128, (3, 3), padding="same")(dec_2s)
    dec_3 = BatchNormalization()(dec_3)
    dec_3s = Conv2D(64, (3, 3), padding="same")(dec_3)
    dec_3s = BatchNormalization(momentum=0.8)(dec_3s)
    return Conv2D(n_classes, (3, 3), padding="same", activation="sigmoid")(dec_3s)


def up2x(layer_input, skip_input, filters, f_size=3):
    u = UpSampling2D(size=2)(layer_input)
    u = Conv2D(filters, kernel_size=f_size, strides=1, padding="same", activation="relu")(u)
    u = BatchNormalization(momentum=0.8)(u)
    return Concatenate()([u, skip_input])


def build_suimnet(base="VGG", n_classes=5, vgg_weights=None):
    im_w, im_h = INPUT_SIZES[base]
    if base == "RSB":
        img_input, feats = encoder_rsb(im_h, im_w)
        return Model(inputs=img_input, outputs=decoder_rsb(feats, n_classes))
    # Training starts from ImageNet VGG16 weights, as in the paper. For inference
    # the SUIM checkpoint overwrites every layer, so no download is needed.
    vgg = VGG16(input_shape=(im_h, im_w, 3), include_top=False, weights=vgg_weights)
    pool1 = vgg.get_layer("block1_pool").output
    pool2 = vgg.get_layer("block2_pool").output
    pool3 = vgg.get_layer("block3_pool").output
    pool4 = vgg.get_layer("block4_pool").output
    dec1 = up2x(pool4, pool3, 512)
    dec2 = up2x(dec1, pool2, 256)
    dec3 = up2x(dec2, pool1, 128)
    dec4 = UpSampling2D(size=2)(dec3)
    out = Conv2D(n_classes, (3, 3), padding="same", activation="sigmoid", name="output")(dec4)
    return Model(vgg.input, out)


def load_suimnet(base, ckpt_path):
    model = build_suimnet(base)
    model.load_weights(str(ckpt_path))
    return model
