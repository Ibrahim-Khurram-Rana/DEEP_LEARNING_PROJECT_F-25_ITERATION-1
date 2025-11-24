import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

def evaluate_model(model_path='best_rs_xception.h5'):
    """
    Evaluate the trained model and generate performance metrics
    """
    # Load test data
    X_test = np.load('X_test.npy')
    y_test = np.load('y_test.npy')
    
    # Load model
    model = keras.models.load_model(model_path)
    
    # Make predictions
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Emotion labels for FER2013
    emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=emotion_labels))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=emotion_labels,
                yticklabels=emotion_labels)
    plt.title('Confusion Matrix - RS-Xception on FER2013')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.show()
    
    # Calculate per-class accuracy
    per_class_accuracy = cm.diagonal() / cm.sum(axis=1)
    
    print("\nPer-class Accuracy:")
    for i, label in enumerate(emotion_labels):
        print(f"{label}: {per_class_accuracy[i] * 100:.2f}%")
    
    # Overall accuracy
    overall_accuracy = np.sum(cm.diagonal()) / np.sum(cm)
    print(f"\nOverall Accuracy: {overall_accuracy * 100:.2f}%")
    
    return y_pred, y_pred_probs

if __name__ == "__main__":
    predictions, probabilities = evaluate_model()