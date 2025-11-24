import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.layers import (
    Conv2D, BatchNormalization, Activation, Add, 
    GlobalAveragePooling2D, Dense, Dropout, Input,
    SeparableConv2D, MaxPooling2D, Multiply
)

def squeeze_excitation_block(input_tensor, ratio=16):
    """
    Squeeze-and-Excitation (SE) block as described in the paper
    """
    channels = input_tensor.shape[-1]
    
    # Squeeze: Global Average Pooling
    se = GlobalAveragePooling2D()(input_tensor)
    
    # Excitation: FC -> ReLU -> FC -> Sigmoid
    se = Dense(channels // ratio, activation='relu')(se)
    se = Dense(channels, activation='sigmoid')(se)
    
    # Reshape for multiplication
    se = layers.Reshape((1, 1, channels))(se)
    
    # Scale
    return Multiply()([input_tensor, se])

def residual_block(x, filters, kernel_size=3, stride=1, use_se=True):
    """
    Residual block with optional SE attention
    """
    shortcut = x
    
    # First convolution
    x = Conv2D(filters, kernel_size, strides=stride, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    
    # Second convolution
    x = Conv2D(filters, kernel_size, padding='same')(x)
    x = BatchNormalization()(x)
    
    # Apply SE block if specified
    if use_se:
        x = squeeze_excitation_block(x)
    
    # Adjust shortcut dimensions if needed
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = Conv2D(filters, 1, strides=stride, padding='same')(shortcut)
        shortcut = BatchNormalization()(shortcut)
    
    # Add residual connection
    x = Add()([x, shortcut])
    x = Activation('relu')(x)
    
    return x

def xception_block(x, filters):
    """
    Modified Xception block with depthwise separable convolutions
    """
    # Depthwise separable convolution
    x = SeparableConv2D(filters, 3, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    
    x = SeparableConv2D(filters, 3, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    
    return x

def build_rs_xception(input_shape=(48, 48, 1), num_classes=7):
    """
    Build RS-Xception model as described in the paper
    Combines ResNet residual connections, SENet attention, and Xception architecture
    """
    inputs = Input(shape=input_shape)
    
    # Entry flow
    x = Conv2D(32, 3, strides=2, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    
    x = Conv2D(64, 3, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    
    # Residual blocks with SE attention
    x = residual_block(x, 128, stride=2, use_se=True)
    x = residual_block(x, 128, use_se=True)
    
    # Xception-style blocks
    x = xception_block(x, 256)
    x = MaxPooling2D(3, strides=2, padding='same')(x)
    
    x = xception_block(x, 512)
    x = MaxPooling2D(3, strides=2, padding='same')(x)
    
    # Final residual block with SE
    x = residual_block(x, 728, use_se=True)
    
    # Global pooling and classification
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs, outputs, name='RS-Xception')
    
    return model

if __name__ == "__main__":
    # Build and display model
    model = build_rs_xception()
    model.summary()
    
    # Count parameters
    total_params = model.count_params()
    print(f"\nTotal parameters: {total_params:,}")