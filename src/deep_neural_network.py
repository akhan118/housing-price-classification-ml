"""
Deep Neural Network Classifier for Housing Price Category Classification
-----------------------------------------------------------------------
This module implements a deeper neural network architecture for housing price classification.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


def train_evaluate_deep_neural_network(X, y, random_state=42, plot=True):
    """
    Train and evaluate a Deep Neural Network for housing price classification.
    
    Parameters:
    -----------
    X : pandas DataFrame
        Feature matrix with selected features
    y : pandas Series
        Target variable (price categories as strings: 'Low', 'Medium', 'High')
    random_state : int
        Random seed for reproducibility
    plot : bool
        Whether to create and save visualization plots
        
    Returns:
    --------
    dict
        Dictionary containing model, metrics, and evaluation results
    """
    print("\n" + "="*80)
    print("ADVANCED DEEP NEURAL NETWORK MODEL TRAINING AND EVALUATION")
    print("="*80)
    
    # Set random seeds for reproducibility
    np.random.seed(random_state)
    import tensorflow as tf
    tf.random.set_seed(random_state)
    
    # Label encode the target variable
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)  # Convert price categories to integers
    print(f"Encoded target classes: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    # One-hot encode for neural network
    y_onehot = to_categorical(y_encoded)
    
    # Train/test split
    X_train, X_test, y_train_onehot, y_test_onehot = train_test_split(
        X, y_onehot, test_size=0.2, stratify=y_encoded, random_state=random_state
    )
    
    # Convert to float32 to ensure TensorFlow compatibility
    X_train = X_train.astype('float32')
    X_test = X_test.astype('float32')
    y_train_onehot = y_train_onehot.astype('float32')
    y_test_onehot = y_test_onehot.astype('float32')
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    
    # Build the neural network model with a deeper architecture
    model = Sequential([
        # Input layer
        Dense(128, input_shape=(X.shape[1],), activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        
        # Hidden layers
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(32, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        
        # Output layer
        Dense(len(le.classes_), activation='softmax')
    ])
    
    # Compile the model with Adam optimizer
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Print model summary
    print("\nModel Summary:")
    model.summary()
    
    # Add callbacks for training optimization
    callbacks = [
        # Early stopping to prevent overfitting
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        ),
        # Reduce learning rate when plateauing
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=0.00001
        )
    ]
    
    # Train the model
    history = model.fit(
        X_train, y_train_onehot,
        epochs=100,  # Maximum epochs (early stopping will likely trigger before this)
        batch_size=32,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate on test data
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test_onehot, axis=1)
    
    # Calculate test accuracy
    test_loss, test_accuracy = model.evaluate(X_test, y_test_onehot, verbose=0)
    print(f"\nTest Accuracy: {test_accuracy:.4f}")
    
    # Print classification report
    print("\nDeep Neural Network Classification Report:")
    report = classification_report(y_true, y_pred, target_names=le.classes_, output_dict=True)
    print(classification_report(y_true, y_pred, target_names=le.classes_))
    
    # Print confusion matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)
    
    # Calculate ROC AUC
    roc_auc = roc_auc_score(y_test_onehot, y_pred_probs, multi_class='ovr')
    print(f"\nROC AUC Score: {roc_auc:.4f}")
    
    if plot:
        # Plot confusion matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=le.classes_, yticklabels=le.classes_)
        plt.title('Deep Neural Network Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('deep_nn_confusion_matrix.png')
        plt.close()
        
        # Plot training history
        plt.figure(figsize=(12, 5))
        
        # Plot accuracy
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        # Plot loss
        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('deep_nn_training_history.png')
        plt.close()
        
        # Feature importance analysis (use gradients or permutation importance)
        # This is a simplified approach - we'll use permutation of features to estimate importance
        print("\nCalculating feature importance (this might take a moment)...")
        feature_importance = {}
        baseline_accuracy = test_accuracy
        
        # Convert test data to numpy for faster operations during permutation
        X_test_np = X_test.copy().values
        
        for i, feature in enumerate(X.columns):
            # Create a copy of test data as numpy array
            X_test_copy = X_test_np.copy()
            # Permute one feature
            X_test_copy[:, i] = np.random.permutation(X_test_copy[:, i])
            # Evaluate model with permuted feature
            _, permuted_accuracy = model.evaluate(X_test_copy, y_test_onehot, verbose=0)
            # Calculate importance as drop in accuracy
            importance = baseline_accuracy - permuted_accuracy
            feature_importance[feature] = importance
        
        # Create DataFrame for feature importance
        importance_df = pd.DataFrame({
            'Feature': list(feature_importance.keys()),
            'Importance': list(feature_importance.values())
        }).sort_values('Importance', ascending=False)
        
        # Plot top 10 features
        plt.figure(figsize=(12, 6))
        sns.barplot(x='Importance', y='Feature', data=importance_df.head(10))
        plt.title('Top 10 Features by Importance (Permutation Method)')
        plt.tight_layout()
        plt.savefig('deep_nn_feature_importance.png')
        plt.close()
        
        print("\nTop 10 most important features for Deep Neural Network:")
        print(importance_df.head(10))
    
    # Store results
    results = {
        'model': model,
        'encoder': le,
        'accuracy': test_accuracy,
        'report': report,
        'confusion_matrix': cm,
        'roc_auc': roc_auc,
        'history': history.history,
        'feature_importance': importance_df if plot else None
    }
    
    return results


if __name__ == "__main__":
    print("This module should be imported and used in data_analysis.py")
