import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import cv2

def load_and_preprocess_fer2013(csv_path):
    """
    Load and preprocess FER2013 dataset according to the paper's methodology
    """
    # Load the CSV file
    df = pd.read_csv(csv_path)
    
    # Extract emotion labels and pixel data
    emotions = df['emotion'].values
    pixels = df['pixels'].values
    
    # Convert pixel strings to numpy arrays
    images = []
    for pixel_sequence in pixels:
        # Split the pixel string and convert to integers
        img = np.array([int(pixel) for pixel in pixel_sequence.split()], dtype=np.uint8)
        # Reshape to 48x48 (FER2013 standard size)
        img = img.reshape(48, 48)
        images.append(img)
    
    images = np.array(images)
    
    # Normalize pixel values to [0, 1]
    images = images.astype('float32') / 255.0
    
    # Add channel dimension for grayscale images
    images = np.expand_dims(images, axis=-1)
    
    return images, emotions

def augment_data(images, labels):
    """
    Apply data augmentation as described in the paper
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode='nearest'
    )
    
    return datagen

def prepare_datasets(csv_path, test_size=0.2, val_size=0.1):
    """
    Prepare train, validation, and test datasets
    """
    # Load data
    images, labels = load_and_preprocess_fer2013(csv_path)
    
    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(
        images, labels, test_size=test_size, random_state=42, stratify=labels
    )
    
    # Split train into train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size, random_state=42, stratify=y_train
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test

if __name__ == "__main__":
    # Prepare datasets
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_datasets('FERGIT.csv')
    
    print(f"Training set: {X_train.shape}")
    print(f"Validation set: {X_val.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Save preprocessed data
    np.save('X_train.npy', X_train)
    np.save('X_val.npy', X_val)
    np.save('X_test.npy', X_test)
    np.save('y_train.npy', y_train)
    np.save('y_val.npy', y_val)
    np.save('y_test.npy', y_test)