"""Distill the paired first-program margin, without using clinical targets."""

import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")
tf.config.experimental.enable_op_determinism()
K = tf.keras
SEEDS = [231, 419, 743]


def loss(y, z):
    # Teacher logit distance to threshold. Mix decision loss and robust margin loss.
    y = tf.cast(y, z.dtype)
    err = tf.abs(z - y)
    robust = tf.where(err < 1.0, 0.5 * tf.square(err), err - 0.5)
    ce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=tf.cast(y >= 0, z.dtype), logits=2 * z
    )
    return tf.reduce_mean(robust + 0.60 * ce)


def net(n, kind):
    l = K.layers
    t = l.Input((n,), name="replacement")
    x = l.Dense(48, activation="swish")(t)
    x = l.Dropout(0.08)(x)
    x = l.Dense(24, activation="swish")(x)
    inputs = [t]
    if kind == "cnn":
        wave = l.Input((192, 12), name="wave")
        inputs.append(wave)
        w = wave
        for filters, width in [(16, 9), (24, 7), (32, 5)]:
            w = l.Conv1D(filters, width, padding="same", strides=2, use_bias=False)(w)
            w = l.BatchNormalization()(w)
            w = l.Activation("swish")(w)
        w = l.AveragePooling1D(3)(w)
        w = l.Dense(32, activation="swish")(l.Flatten()(w))
        x = l.Concatenate()([x, w])
        x = l.Dense(24, activation="swish")(x)
    out = l.Dense(1)(x)
    model = K.Model(inputs, out)
    model.compile(
        optimizer=K.optimizers.Adam(learning_rate=0.002, clipnorm=1.0), loss=loss
    )
    return model


def inp(v, w, kind):
    return [v, w] if kind == "cnn" else [v]


def fitnet(v, w, y, fold, algo, kind, seed, S):
    K.backend.clear_session()
    K.utils.set_random_seed(seed)
    model = net(v.shape[1], kind)
    tr = fold <= 8
    va = fold == 9
    stop = K.callbacks.EarlyStopping(
        monitor="val_loss", patience=7, min_delta=0, restore_best_weights=True
    )
    adjust = K.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.4, patience=3, min_lr=0.00008
    )

    class Best(K.callbacks.Callback):
        def on_train_begin(self, logs=None):
            self.val = np.inf

        def on_epoch_end(self, epoch, logs=None):
            if logs["val_loss"] < self.val:
                self.weights = self.model.get_weights()
                self.val = logs["val_loss"]
                self.epoch = epoch + 1

    best = Best()
    log = model.fit(
        inp(v[tr], w[tr], kind),
        y[tr, None].astype("float32"),
        batch_size=256,
        epochs=45,
        validation_data=(inp(v[va], w[va], kind), y[va, None].astype("float32")),
        shuffle=True,
        verbose=0,
        callbacks=[best, stop, adjust],
    )
    assert np.isfinite(best.val)
    np.savez_compressed(S / f"{algo}_{kind}_{seed}.npz", *best.weights)
    print(
        algo,
        kind,
        seed,
        len(log.epoch),
        best.epoch,
        round(best.val, 4),
        model.count_params(),
        flush=True,
    )
    return dict(
        algo=algo,
        kind=kind,
        seed=seed,
        trained_epochs=len(log.epoch),
        chosen_epoch=best.epoch,
        parameters=model.count_params(),
        valid_loss=best.val,
        training_loss=log.history["loss"],
        validation_loss=log.history["val_loss"],
    )


def small_net(kind):
    K.backend.clear_session()
    K.utils.set_random_seed(231)
    l = K.layers
    wave = l.Input((192, 12))
    x = wave
    small = kind == "tiny"
    for filters, width in (
        [(6, 7), (8, 5), (10, 5)] if small else [(16, 9), (24, 7), (32, 5)]
    ):
        x = l.Conv1D(filters, width, strides=2, padding="same", use_bias=False)(x)
        x = l.BatchNormalization()(x)
        x = l.Activation("swish")(x)
    x = l.AveragePooling1D(3)(x)
    x = l.Dense(10 if small else 32, activation="swish")(l.Flatten()(x))
    inputs = [wave]
    if small:
        t = l.Input((81,))
        inputs.append(t)
        h = l.Dense(12, activation="swish")(t)
        h = l.Dropout(0.08)(h)
        x = l.Concatenate()([x, h])
    x = l.Dense(12 if small else 24, activation="swish")(x)
    model = K.Model(inputs, l.Dense(1)(x))
    model.compile(
        optimizer=K.optimizers.Adam(learning_rate=0.002, clipnorm=1.0), loss=loss
    )
    return model


def inputs(w, v, kind):
    return [w, v] if kind == "tiny" else [w]


def fit_small(v, w, y, fold, output):
    tr = fold <= 8
    va = fold == 9
    logs = {}
    for kind in ("tiny", "wave"):
        m = small_net(kind)
        path = output / (kind + ".npz")

        class Best(K.callbacks.Callback):
            def on_train_begin(self, logs=None):
                self.best = np.inf

            def on_epoch_end(self, epoch, logs=None):
                if logs["val_loss"] < self.best:
                    self.epoch = epoch + 1
                    self.best = logs["val_loss"]
                    self.weights = self.model.get_weights()

        best = Best()
        h = m.fit(
            inputs(w[tr], v[tr], kind),
            y[tr, None].astype("float32"),
            batch_size=256,
            epochs=45,
            verbose=0,
            validation_data=(inputs(w[va], v[va], kind), y[va, None].astype("float32")),
            callbacks=[
                best,
                K.callbacks.EarlyStopping(patience=7),
                K.callbacks.ReduceLROnPlateau(patience=3, factor=0.4, min_lr=0.00008),
            ],
        )
        np.savez_compressed(path, *best.weights)
        logs[kind] = dict(
            parameters=m.count_params(),
            best=best.epoch,
            loss=best.best,
            history=h.history,
        )
        print(kind, best.epoch, best.best, m.count_params())
    return logs
