import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from dataloader import load_images_from_folder, process_text_sequences
from model import Phase1Model, Phase2Model
import json
import tensorflow as tf  # Added for cosine similarity

# Constants for file paths
TEST_IMAGES_PATH = 'MRAE/dataset/Test_Images'
TEST_BOOKS_CSV_PATH = 'MRAE/dataset/test_books.csv'
WORD2VEC_MODEL_PATH = 'MRAE/results/word2vec_model.model'

def load_sequences_from_csv(csv_path, text_column='description'):
    try:
        df = pd.read_csv(csv_path)
        sequences = df[text_column].apply(lambda x: x.split()).tolist()
        return sequences
    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found.")
        return []
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return []

def calculate_reconstruction_loss(original, decoded):
    return np.mean(np.square(original - decoded))

def reshape_for_concatenation(X0_features, X1_features):
    if X0_features.shape != X1_features.shape:
        if len(X1_features.shape) > 2:
            X1_features = np.squeeze(X1_features, axis=-1)
        elif len(X0_features.shape) < len(X1_features.shape):
            X0_features = np.expand_dims(X0_features, axis=-1)
    return X0_features, X1_features

def main(test_images, test_sequences, word2vec_model):
    # Step 1: Load test images (X0)
    X0_test, _ = load_images_from_folder(TEST_IMAGES_PATH)

    # Step 2: Process the text sequences to create embeddings (X1)
    X1_test = process_text_sequences(test_sequences, word2vec_model)

    # Ensure X1_test is 3D for model compatibility
    if len(X1_test.shape) == 2:
        X1_test = np.expand_dims(X1_test, axis=-1)

    # Step 3: Transpose X1 to get X2
    X2_test = np.transpose(X1_test, (0, 2, 1))

    # Adjust lengths to match
    min_length = min(len(X0_test), len(X1_test))
    X0_test = X0_test[:min_length]
    X1_test = X1_test[:min_length]
    X2_test = X2_test[:min_length]

    # Phase 1 Testing
    autoencoder_phase1 = Phase1Model()
    X0_test, X1_test = reshape_for_concatenation(X0_test, X1_test)
    decoded_X0, decoded_X1 = autoencoder_phase1.predict([X0_test, X1_test])

    # Calculate reconstruction loss for Phase 1
    loss_X0_phase1 = calculate_reconstruction_loss(X0_test, decoded_X0)
    loss_X1_phase1 = calculate_reconstruction_loss(X1_test, decoded_X1)
    print(f"Phase 1 Reconstruction Loss - X0: {loss_X0_phase1:.4f}, X1: {loss_X1_phase1:.4f}")
    
    # Phase 2 Testing
    autoencoder_phase2 = Phase2Model()
    decoded_X0_phase2, decoded_X1_phase2, decoded_X2, X1_double_prime = autoencoder_phase2.predict([X0_test, X1_test, X2_test])

    # Calculate reconstruction loss for Phase 2
    loss_X0_phase2 = calculate_reconstruction_loss(X0_test, decoded_X0_phase2)
    loss_X1_phase2 = calculate_reconstruction_loss(X1_test, decoded_X1_phase2)
    loss_X2_phase2 = calculate_reconstruction_loss(X2_test, decoded_X2)
    loss_X1_double_prime = calculate_reconstruction_loss(X1_test, X1_double_prime)
    print(f"Phase 2 Reconstruction Loss - X0: {loss_X0_phase2:.4f}, X1: {loss_X1_phase2:.4f}, X2: {loss_X2_phase2:.4f}, X1_double_prime: {loss_X1_double_prime:.4f}")

    # Cosine Similarity Calculation between X0' and X1_double_prime
    joint_representation = decoded_X0_phase2  # X0' as joint representation
    full_combined_representation = X1_double_prime  # X1_double_prime

    # Project the joint representation to match the size of the word embedding representation
    joint_representation_flat = tf.reshape(joint_representation, [joint_representation.shape[0], -1])

    # Use a Dense layer to reduce the dimensionality to match X1's dimensionality (300)
    joint_representation_reduced = tf.keras.layers.Dense(300)(joint_representation_flat)

    # Now calculate cosine similarity
    cosine_similarity = tf.reduce_sum(
        tf.nn.l2_normalize(joint_representation_reduced, axis=1) *
        tf.nn.l2_normalize(full_combined_representation, axis=1),
        axis=1
    )

    average_cosine_similarity = tf.reduce_mean(cosine_similarity)
    print("Average Cosine Similarity:", average_cosine_similarity.numpy())

    # Calculate total loss: L (total) = LMSE(X0’, X0)+LMSE(X1’, X1)+LMSE(X2’, X2)+LMSE(X1’’, X1)   
    total_loss = (calculate_reconstruction_loss(decoded_X0_phase2, X0_test) +
                  calculate_reconstruction_loss(decoded_X1_phase2, X1_test) +
                  calculate_reconstruction_loss(decoded_X2, X2_test) +
                  calculate_reconstruction_loss(X1_double_prime, X1_test))

    print(f"Total Reconstruction Loss (L total): {total_loss:.4f}")

    # Save joint representation (X0') and full combined representation (X1_double_prime) as .npy files
    save_path = 'MRAE/results'  # Ensure the path ends with a trailing backslash or use a forward slash (`/`) consistently
    # Save files
    np.save(os.path.join(save_path, 'joint_representation.npy'), joint_representation)
    np.save(os.path.join(save_path, 'full_combined_representation.npy'), full_combined_representation)

    print("Representations saved as .npy files successfully.")

    # Save testing results to JSON file
    test_results = {
        'phase1_loss': {
            'X0_prime': float(loss_X0_phase1),
            'X1_prime': float(loss_X1_phase1)
        },
        'phase2_loss': {
            'X0_prime': float(loss_X0_phase2),
            'X1_prime': float(loss_X1_phase2),
            'X2_prime': float(loss_X2_phase2),
            'X1_double_prime': float(loss_X1_double_prime)
        },
        'cosine_similarity': float(average_cosine_similarity.numpy()),
        'total_loss': float(total_loss)
    }

    with open('MRAE\results\test_results.json', 'w') as f:
        json.dump(test_results, f, indent=4)

    print("Test results saved to test_results.json")

if __name__ == "__main__":
    # Load test data
    test_sequences = load_sequences_from_csv(TEST_BOOKS_CSV_PATH)
    word2vec_model = Word2Vec.load(WORD2VEC_MODEL_PATH)

    # Run testing
    main(test_images=None, test_sequences=test_sequences, word2vec_model=word2vec_model)
