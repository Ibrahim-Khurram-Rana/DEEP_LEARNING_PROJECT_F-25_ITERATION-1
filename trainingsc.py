import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)
from tensorflow.keras.optimizers import Adam
from rsexception import build_rs_xception  # Changed from rs_xception_model
from preprocess_data import augment_data
import datetime

def train_rs_xception():
    """
    Train RS-Xception model following the paper's methodology
    """
    # Load preprocessed data
    X_train = np.load('X_train.npy')
    X_val = np.load('X_val.npy')
    X_test = np.load('X_test.npy')
    y_train = np.load('y_train.npy')
    y_val = np.load('y_val.npy')
    y_test = np.load('y_test.npy')
    
    # Convert labels to categorical
    num_classes = 7  # FER2013 has 7 emotion classes
    y_train_cat = keras.utils.to_categorical(y_train, num_classes)
    y_val_cat = keras.utils.to_categorical(y_val, num_classes)
    y_test_cat = keras.utils.to_categorical(y_test, num_classes)
    
    # Build model
    model = build_rs_xception(input_shape=(48, 48, 1), num_classes=num_classes)
    
    # Compile model with parameters from the paper
    optimizer = Adam(learning_rate=0.001)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Setup callbacks
    log_dir = f"logs/fit/{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    callbacks = [
        ModelCheckpoint(
            'best_rs_xception.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=20,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        TensorBoard(log_dir=log_dir, histogram_freq=1)
    ]
    
    # Data augmentation
    datagen = augment_data(X_train, y_train_cat)
    
    # Training parameters from the paper
    batch_size = 64
    epochs = 100
    
    # Train model
    history = model.fit(
        datagen.flow(X_train, y_train_cat, batch_size=batch_size),
        epochs=epochs,
        validation_data=(X_val, y_val_cat),
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate on test set
    test_loss, test_accuracy = model.evaluate(X_test, y_test_cat, verbose=1)
    print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Save final model
    model.save('rs_xception_final.h5')
    
    return model, history

if __name__ == "__main__":
    model, history = train_rs_xception()