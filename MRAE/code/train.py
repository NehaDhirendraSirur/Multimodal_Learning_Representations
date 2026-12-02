import numpy as np
from gensim.models import Word2Vec
from dataloader import load_images_from_folder, process_text_sequences
from model import Phase1Model, Phase2Model

# Function for Phase 1 training
def train_phase1(train_images, train_sequences, word2vec_model):
    # Convert text sequences to word embeddings
    X1_train = process_text_sequences(train_sequences, word2vec_model)  

    # Ensure X1_train is 3D
    if len(X1_train.shape) == 2:
        X1_train = np.expand_dims(X1_train, axis=-1)  

    # Reshape X1_train to have shape (num_samples, 300)
    X1_train = X1_train.reshape(X1_train.shape[0], X1_train.shape[1])

    # Load images and preprocess them (assuming images are preprocessed already)
    X0_train, _ = load_images_from_folder(train_images)

    # Instantiate and compile the Phase 1 model
    autoencoder_phase1 = Phase1Model()
    autoencoder_phase1.compile(optimizer='adam', loss='mean_squared_error')

    # Train Phase 1 model
    autoencoder_phase1.fit(
        [X0_train, X1_train],
        [X0_train, X1_train],
        epochs=1,   #set the epochs
        batch_size=32,
        validation_split=0.2
    )

    # Save the model in TensorFlow SavedModel format
    phase1_model_path = 'MRAE/results/phase1_model'
    autoencoder_phase1.save(phase1_model_path, save_format="tf")  # Save in SavedModel format
    print(f"Phase 1 model saved in TensorFlow SavedModel format at {phase1_model_path}")
    # Save the model weights only
    phase1_weights_path = 'MRAE/results/phase1_weights.weights.h5'
    autoencoder_phase1.save_weights(phase1_weights_path)
    print(f"Phase 1 weights saved at {phase1_weights_path}")

    # print(f"Phase 1 model and weights saved at {phase1_model_path} and {phase1_weights_path}")

    return {"status": "Phase 1 training completed"}

# Function for Phase 2 training
def train_phase2(train_images, train_sequences, word2vec_model):
    # Convert text sequences to word embeddings
    X1_train = process_text_sequences(train_sequences, word2vec_model)  # Convert text to embeddings

    # Ensure X1_train is 3D
    if len(X1_train.shape) == 2:
        X1_train = np.expand_dims(X1_train, axis=-1)  # Add a new dimension if 2D

    # Reshape X1_train to have shape (num_samples, 300)
    X1_train = X1_train.reshape(X1_train.shape[0], X1_train.shape[1])

    # Create X2_train as the copy of X1_train
    X2_train = np.copy(X1_train)

    # Load images and preprocess them (assuming images are preprocessed already)
    X0_train, _ = load_images_from_folder(train_images)

    # Instantiate and compile the Phase 2 model
    autoencoder_phase2 = Phase2Model()
    autoencoder_phase2.compile(optimizer='adam', loss='mean_squared_error')

    # Train Phase 2 model
    autoencoder_phase2.fit(
        [X0_train, X1_train, X2_train],
        [X0_train, X1_train, X2_train, X1_train],  # Adjust output as needed
        epochs=1,    #set the epochs
        batch_size=32,
        validation_split=0.2
    )

    phase2_model_path = 'MRAE/results/phase2_model'
    autoencoder_phase2.save(phase2_model_path, save_format="tf")  # Save in SavedModel format
    print(f"Phase 2 model saved in TensorFlow SavedModel format at {phase2_model_path}")
    phase2_weights_path = 'MRAE/results/phase2_weights.weights.h5'
    autoencoder_phase2.save_weights(phase2_weights_path)
    print(f"Phase 2 weights saved at {phase2_weights_path}")

    # print(f"Phase 2 model and weights saved at {phase2_model_path} and {phase2_weights_path}")

    return {"status": "Phase 2 training completed"}
