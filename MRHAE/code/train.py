import numpy as np
from gensim.models import Word2Vec
from dataloader import load_images_from_folder, process_text_sequences
from model import Phase1Model, Phase2Model

# Function for Phase 1 training
def train_phase1(train_images, train_sequences, word2vec_model):
    # Convert text sequences to word embeddings
    X1_train = process_text_sequences(train_sequences, word2vec_model)

    # Ensure X1_train is 2D (num_samples, 300)
    if len(X1_train.shape) == 3:  # Remove extra dimension if already present
        X1_train = X1_train.reshape(X1_train.shape[0], -1)

    # Load images and preprocess them
    X0_train, _ = load_images_from_folder(train_images)
    
    # Ensure equal number of samples
    min_samples = min(len(X0_train), len(X1_train))
    X0_train = X0_train[:min_samples]
    X1_train = X1_train[:min_samples]

    # Instantiate and compile the Phase 1 model
    autoencoder_phase1 = Phase1Model()
    autoencoder_phase1.compile(optimizer='adam', loss='mean_squared_error')

    # Train Phase 1 model
    autoencoder_phase1.fit(
        [X0_train, X1_train],
        [X0_train, X1_train],
        epochs=1,
        batch_size=16,
        validation_split=0.2
    )

    # Extract and save the joint representation from the encoder
    joint_representation = autoencoder_phase1.encoder.predict([X0_train, X1_train])
    np.save('MRHAE/results/joint_representation_phase1.npy', joint_representation)
    print(f"Joint representation (Phase 1) saved at MRHAE/results/joint_representation_phase1.npy")

    # Save the model in TensorFlow SavedModel format
    phase1_model_path = 'MRHAE/results/phase1_model.keras'  # Ensure the path ends with .keras
    autoencoder_phase1.save(phase1_model_path)
    print(f"Phase 1 model saved in TensorFlow SavedModel format at {phase1_model_path}")

    # Save the model weights only
    phase1_weights_path = 'MRHAE/results/phase1_weights.weights.h5'
    autoencoder_phase1.save_weights(phase1_weights_path)
    print(f"Phase 1 weights saved at {phase1_weights_path}")


    # print(f"Phase 1 model and weights saved at {phase1_model_path} and {phase1_weights_path}")

    return {"status": "Phase 1 training completed"}


def train_phase2(train_images, train_sequences, word2vec_model):
    # Convert text sequences to word embeddings
    X1_train = process_text_sequences(train_sequences, word2vec_model)

    # Ensure X1_train is 2D (num_samples, 300)
    if len(X1_train.shape) == 3:  # Remove extra dimension if already present
        X1_train = X1_train.reshape(X1_train.shape[0], -1)

    # Create X2_train as the copy of X1_train
    X2_train = np.copy(X1_train)

    # Load images and preprocess them
    X0_train, _ = load_images_from_folder(train_images)

    # Ensure equal number of samples
    min_samples = min(len(X0_train), len(X1_train))
    X0_train = X0_train[:min_samples]
    X1_train = X1_train[:min_samples]
    X2_train = X2_train[:min_samples]

    # Sanity check
    print(f"Phase 2: {min_samples} samples for training.")
    print(f"Image shape: {X0_train.shape}, Text embedding shape: {X1_train.shape}, X2 shape: {X2_train.shape}")

    # Instantiate and compile the Phase 2 model
    autoencoder_phase2 = Phase2Model()
    autoencoder_phase2.compile(
        optimizer="adam",
        loss={
            "X0_prime": "mse",
            "X1_prime": "mse",
            "X2_prime": "mse",
            "X1_double_prime": "mse"
        }
    )

    # Train Phase 2 model
    autoencoder_phase2.fit(
        [X0_train, X1_train, X2_train],
        {
            "X0_prime": X0_train,
            "X1_prime": X1_train,
            "X2_prime": X2_train,
            "X1_double_prime": X1_train
        },
        epochs=1,
        batch_size=16,
        validation_split=0.2
    )


    # Extract joint representation and combined representation
    joint_representation = autoencoder_phase2.encoder.predict([X0_train, X1_train, X2_train])
    full_combined_representation = np.matmul(joint_representation, X2_train.T)

    # Save the representations
    np.save('MRHAE/results/joint_representation_phase2.npy', joint_representation)
    np.save('MRHAE/results/full_combined_representation.npy', full_combined_representation)
    print(f"Joint representation (Phase 2) saved at MRHAE/results/joint_representation_phase2.npy")
    print(f"Full combined representation saved at MRHAE/results/full_combined_representation.npy")

    # Save the model in TensorFlow SavedModel format
    phase2_model_path = 'MRHAE/results/phase2_model.keras'  # Ensure the path ends with .keras
    autoencoder_phase2.save(phase2_model_path)
    print(f"Phase 2 model saved in TensorFlow SavedModel format at {phase2_model_path}")

    # Save the model weights only
    phase2_weights_path = 'MRHAE/results/phase2_weights.weights.h5'
    autoencoder_phase2.save_weights(phase2_weights_path)
    print(f"Phase 2 weights saved at {phase2_weights_path}")

    return {"status": "Phase 2 training completed"}
