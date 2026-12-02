import os
import numpy as np
from gensim.models import Word2Vec
from dataloader import load_images_from_folder, process_text_sequences
from model import Phase1Model_VAE, Phase2Model_VAE


# Function for Phase 1 training
def train_phase1(train_images_folder, train_sequences, word2vec_model):
    # Convert text sequences to word embeddings
    X1_train = process_text_sequences(train_sequences, word2vec_model)

    # Ensure X1_train is 3D
    if len(X1_train.shape) == 2:
        X1_train = np.expand_dims(X1_train, axis=-1)  # Add a new dimension if 2D

    # Reshape X1_train to have shape (num_samples, 300)
    X1_train = X1_train.reshape(X1_train.shape[0], X1_train.shape[1])

    # Load and preprocess images
    X0_train, _ = load_images_from_folder(train_images_folder)
    # X0_train = np.array(X0_train)  # Convert to NumPy array

    # Ensure equal number of samples
    min_samples = min(len(X0_train), len(X1_train))
    X0_train = X0_train[:min_samples]
    X1_train = X1_train[:min_samples]

    # Sanity check
    print(f"Phase 1: {min_samples} samples for training.")
    print(f"Image shape: {X0_train.shape}, Text embedding shape: {X1_train.shape}")

    # Instantiate and compile the Phase 1 VAE model
    autoencoder_phase1 = Phase1Model_VAE()
    autoencoder_phase1.compile(optimizer='adam', loss=['mse', 'mse'])

    # Train Phase 1 model
    autoencoder_phase1.fit(
        [X0_train, X1_train],  # Inputs: image and text embeddings
        [X0_train, X1_train],  # Outputs: reconstructed image and text embeddings
        epochs=1,  # Increase epochs as needed
        batch_size=32,
        validation_split=0.2
    )

    # Save the model and weights
   # Save the model and weights
    phase1_model_path = os.path.join('MRVAE/results/', 'phase1_model')
    phase1_weights_path = os.path.join('MRVAE/results/', 'phase1_weights.weights.h5')

    # Save in .keras format
    autoencoder_phase1.save(f"{phase1_model_path}.keras")
    autoencoder_phase1.save_weights(phase1_weights_path)
    print(f"Phase 1 model saved at {phase1_model_path}.keras")
    print(f"Phase 1 weights saved at {phase1_weights_path}")


    return {"status": "Phase 1 training completed"}


# Function for Phase 2 training
def train_phase2(train_images_folder, train_sequences, word2vec_model):
    # Convert text sequences to word embeddings
    X1_train = process_text_sequences(train_sequences, word2vec_model)

    if len(X1_train.shape) == 2:
        X1_train = np.expand_dims(X1_train, axis=-1)  # Add a new dimension if 2D

    # Reshape X1_train to have shape (num_samples, 300)
    X1_train = X1_train.reshape(X1_train.shape[0], X1_train.shape[1])

    # Create X2_train as the copy of X1_train
    X2_train = np.copy(X1_train)

    # Load and preprocess images
    X0_train, _ = load_images_from_folder(train_images_folder)
    # X0_train = np.array(X0_train)

    # Ensure equal number of samples
    min_samples = min(len(X0_train), len(X1_train))
    X0_train = X0_train[:min_samples]
    X1_train = X1_train[:min_samples]
    X2_train = X2_train[:, :min_samples]  # Adjust X2 dimensions to match

    # Sanity check
    print(f"Phase 2: {min_samples} samples for training.")
    print(f"Image shape: {X0_train.shape}, Text embedding shape: {X1_train.shape}, X2 shape: {X2_train.shape}")

    # Instantiate and compile the Phase 2 VAE model
    autoencoder_phase2 = Phase2Model_VAE()
    autoencoder_phase2.compile(optimizer='adam', loss=['mse', 'mse', 'mse', 'mse'])

    # Train Phase 2 model
    autoencoder_phase2.fit(
        [X0_train, X1_train, X2_train],  # Inputs: image, text, and X2 embeddings
        [X0_train, X1_train, X2_train, X1_train],  # Outputs: reconstructed image, text, X2, and X1''
        epochs=1,  # Increase epochs as needed
        batch_size=32,
        validation_split=0.2
    )

    # Save the model and weights
    phase2_model_path = os.path.join('MRVAE/results/', 'phase2_model')
    phase2_weights_path = os.path.join('MRVAE/results/', 'phase2_weights.weights.h5')

    # Save in .keras format
    autoencoder_phase2.save(f"{phase2_model_path}.keras")
    autoencoder_phase2.save_weights(phase2_weights_path)
    print(f"Phase 2 model saved at {phase2_model_path}.keras")
    print(f"Phase 2 weights saved at {phase2_weights_path}")


    return {"status": "Phase 2 training completed"}
