"""
utils/train.py
Training pipeline for CNN / BiLSTM / Hybrid models on CSE-CIC-IDS2018.

Usage:
    python utils/train.py --model hybrid --epochs 50 --batch-size 512
"""

import argparse
import logging
import os
import numpy as np
import joblib
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_cnn(input_dim: int, num_classes: int):
    from tensorflow import keras
    from tensorflow.keras import layers

    inp = keras.Input(shape=(input_dim,), name="features")
    x   = layers.Reshape((input_dim, 1))(inp)

    x = layers.Conv1D(64, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(128, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalMaxPooling1D()(x)

    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    out = layers.Dense(num_classes, activation="softmax", name="output")(x)
    model = keras.Model(inp, out, name="cnn_ids2018")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_bilstm(seq_len: int, input_dim: int, num_classes: int):
    from tensorflow import keras
    from tensorflow.keras import layers

    inp = keras.Input(shape=(seq_len, input_dim), name="sequence")
    x   = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(inp)
    x   = layers.Bidirectional(layers.LSTM(64))(x)
    x   = layers.Dense(128, activation="relu")(x)
    x   = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax", name="output")(x)
    model = keras.Model(inp, out, name="bilstm_ids2018")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_hybrid(input_dim: int, seq_len: int, num_classes: int):
    """CNN branch + BiLSTM branch — concatenated."""
    from tensorflow import keras
    from tensorflow.keras import layers

    # CNN branch (spatial features)
    cnn_in = keras.Input(shape=(input_dim,), name="flat_features")
    c = layers.Reshape((input_dim, 1))(cnn_in)
    c = layers.Conv1D(64, 3, activation="relu", padding="same")(c)
    c = layers.BatchNormalization()(c)
    c = layers.GlobalMaxPooling1D()(c)

    # BiLSTM branch (temporal features)
    lstm_in = keras.Input(shape=(seq_len, input_dim), name="sequence")
    l = layers.Bidirectional(layers.LSTM(64))(lstm_in)

    # Merge
    merged = layers.Concatenate()([c, l])
    x = layers.Dense(256, activation="relu")(merged)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = keras.Model([cnn_in, lstm_in], out, name="hybrid_ids2018")
    model.compile(
        optimizer=keras.optimizers.Adam(5e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(args):
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.metrics import classification_report, f1_score

    # ── Load & preprocess ────────────────────────────────────────────────────
    from modules.preprocessor import CICPreprocessor
    proc = CICPreprocessor()

    logger.info("Loading CIC-IDS2018 dataset from %s", args.data_dir)
    df = proc.load_all_csvs(args.data_dir)
    df = proc.clean(df)

    X, y_raw, _ = proc.extract_features(df)
    y_raw = proc.normalise_labels(y_raw)

    # Encode labels
    le = LabelEncoder()
    y  = le.fit_transform(y_raw)
    logger.info("Classes: %s", le.classes_)

    # SMOTE for imbalance
    if args.smote:
        X, y = proc.apply_smote(X, y)

    # Train/val/test split
    X_train, X_val, X_test, y_train, y_val, y_test = proc.split(X, y)

    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # ── Save artefacts ───────────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, out_dir / "scaler.pkl")
    joblib.dump(le,     out_dir / "label_encoder.pkl")
    logger.info("Saved scaler + label encoder to %s", out_dir)

    num_classes = len(le.classes_)
    input_dim   = X_train.shape[1]
    seq_len     = 20

    from tensorflow import keras

    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3),
        keras.callbacks.ModelCheckpoint(
            str(out_dir / f"{args.model}_ids2018.h5"),
            save_best_only=True, monitor="val_accuracy",
        ),
    ]

    # ── Build & train ────────────────────────────────────────────────────────
    if args.model == "cnn":
        model = build_cnn(input_dim, num_classes)
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=args.epochs,
            batch_size=args.batch_size,
            callbacks=callbacks,
        )

    elif args.model == "bilstm":
        # Reshape to (samples, seq_len, features)
        def to_seq(arr):
            n = arr.shape[0]
            tiles = np.tile(arr[:, np.newaxis, :], (1, seq_len, 1))
            return tiles
        model = build_bilstm(seq_len, input_dim, num_classes)
        history = model.fit(
            to_seq(X_train), y_train,
            validation_data=(to_seq(X_val), y_val),
            epochs=args.epochs,
            batch_size=args.batch_size,
            callbacks=callbacks,
        )

    else:  # hybrid
        def to_seq(arr):
            return np.tile(arr[:, np.newaxis, :], (1, seq_len, 1))
        model = build_hybrid(input_dim, seq_len, num_classes)
        history = model.fit(
            [X_train, to_seq(X_train)], y_train,
            validation_data=([X_val, to_seq(X_val)], y_val),
            epochs=args.epochs,
            batch_size=args.batch_size,
            callbacks=callbacks,
        )

    # ── Evaluate ─────────────────────────────────────────────────────────────
    if args.model == "bilstm":
        y_pred_probs = model.predict(to_seq(X_test))
    elif args.model == "hybrid":
        y_pred_probs = model.predict([X_test, to_seq(X_test)])
    else:
        y_pred_probs = model.predict(X_test)

    y_pred = np.argmax(y_pred_probs, axis=1)
    logger.info("\n%s", classification_report(y_test, y_pred, target_names=le.classes_))
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    logger.info("Macro F1: %.4f", macro_f1)

    model.save(str(out_dir / f"{args.model}_ids2018.h5"))
    logger.info("Model saved to %s", out_dir / f"{args.model}_ids2018.h5")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train IDS model on CIC-IDS2018")
    parser.add_argument("--model",      choices=["cnn","bilstm","hybrid"], default="hybrid")
    parser.add_argument("--data-dir",   default="data/cic_ids2018")
    parser.add_argument("--output-dir", default="models/saved")
    parser.add_argument("--epochs",     type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--smote",      action="store_true")
    train(parser.parse_args())
