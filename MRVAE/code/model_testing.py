import numpy as np
import tensorflow as tf
from gensim.models import Word2Vec
from dataloader import load_images_from_folder, process_text_sequences
from model import Phase1Model_VAE, Phase2Model_VAE
import os
import pandas as pd

TEST_IMAGES_PATH = r'MRVAE/dataset/Test_Images'
TEST_BOOKS_CSV_PATH = r'MRVAE/dataset/test_books.csv'
WORD2VEC_MODEL_PATH = r'MRVAE/results/word2vec_model.model'

def load_sequences_from_csv(csv_path, text_column='description'):
    try:
        df = pd.read_csv(csv_path)
        sequences = df[text_column].apply(lambda x: x.split() if isinstance(x, str) else []).tolist()
        return sequences
    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found.")
        return []
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return []


def predict_in_batches(model, inputs, batch_size=1200):  # Change to 1200
    num_samples = inputs[0].shape[0]
    outputs = []

    for i in range(0, num_samples, batch_size):
        batch_inputs = [inp[i:i + batch_size] for inp in inputs]
        batch_outputs = model.predict(batch_inputs)

        if isinstance(batch_outputs, list):
            if len(outputs) == 0:
                outputs = [[] for _ in batch_outputs]
            for j, output in enumerate(batch_outputs):
                outputs[j].append(output)
        else:
            outputs.append(batch_outputs)

    if isinstance(outputs, list) and len(outputs) > 0 and isinstance(outputs[0], list):
        concatenated_outputs = []
        for output_list in outputs:
            max_shape = max([output.shape[1] for output in output_list])
            padded_outputs = [
                np.pad(output, [(0, 0), (0, max_shape - output.shape[1])]) for output in output_list
            ]
            concatenated_outputs.append(np.concatenate(padded_outputs, axis=0))
        return concatenated_outputs
    else:
        max_shape = max([output.shape[1] for output in outputs])
        padded_outputs = [
            np.pad(output, [(0, 0), (0, max_shape - output.shape[1])]) for output in outputs
        ]
        return np.concatenate(padded_outputs, axis=0)


def calculate_reconstruction_loss_in_batches(original, decoded, batch_size=1200):  # Change to 1200
    total_loss = 0.0
    num_samples = original.shape[0]

    for i in range(0, num_samples, batch_size):
        batch_original = original[i:i + batch_size]
        batch_decoded = decoded[i:i + batch_size]

        if isinstance(batch_decoded, tf.RaggedTensor):
            batch_decoded = batch_decoded.to_tensor()

        batch_original = np.array(batch_original, dtype=np.float32)
        batch_decoded = np.array(batch_decoded, dtype=np.float32)

        # Handle extra dimensions in batch_decoded
        if len(batch_decoded.shape) > len(batch_original.shape):
            batch_decoded = np.mean(batch_decoded, axis=1)  # Reduce extra dimension

        if batch_original.shape != batch_decoded.shape:
            if batch_decoded.shape[1] > batch_original.shape[1]:
                batch_decoded = batch_decoded[:, :batch_original.shape[1], :]
            elif batch_decoded.shape[1] < batch_original.shape[1]:
                batch_decoded = np.pad(batch_decoded, [(0, 0), (0, batch_original.shape[1] - batch_decoded.shape[1]), (0, 0)])

        batch_loss = np.mean((batch_original - batch_decoded) ** 2)
        total_loss += batch_loss * len(batch_original)

    return total_loss / num_samples


def reshape_for_concatenation(X0_features, X1_features):
    if X0_features.shape != X1_features.shape:
        if len(X1_features.shape) > 2:
            X1_features = np.squeeze(X1_features, axis=-1)
        elif len(X0_features.shape) < len(X1_features.shape):
            X0_features = np.expand_dims(X0_features, axis=-1)
    return X0_features, X1_features


def main(test_sequences, word2vec_model):
    save_path = 'MRVAE/results/'
    os.makedirs(save_path, exist_ok=True)

    try:
        X0_test, _ = load_images_from_folder(TEST_IMAGES_PATH)
    except Exception as e:
        print(f"Error loading test images: {e}")
        return

    try:
        X1_test = process_text_sequences(test_sequences, word2vec_model)
    except Exception as e:
        print(f"Error processing text sequences: {e}")
        return

    if len(X1_test.shape) == 2:
        X1_test = np.expand_dims(X1_test, axis=-1)

    X2_test = np.transpose(X1_test, (0, 2, 1))
    # Limit X2_test to 4000 samples
    X2_test = X2_test[:4000]

    min_length = min(len(X0_test), len(X1_test))
    X0_test, X1_test, X2_test = X0_test[:min_length], X1_test[:min_length], X2_test[:min_length]

    autoencoder_phase1 = Phase1Model_VAE()
    X0_test, X1_test = reshape_for_concatenation(X0_test, X1_test)
    decoded_X0, decoded_X1 = autoencoder_phase1.predict([X0_test, X1_test])

    loss_X0_phase1 = calculate_reconstruction_loss_in_batches(X0_test, decoded_X0)
    loss_X1_phase1 = calculate_reconstruction_loss_in_batches(X1_test, decoded_X1)
    print(f"Phase 1 Reconstruction Loss - X0: {loss_X0_phase1:.4f}, X1: {loss_X1_phase1:.4f}")

    autoencoder_phase2 = Phase2Model_VAE()
    decoded_X0_phase2, decoded_X1_phase2, decoded_X2, X1_double_prime = autoencoder_phase2.predict([X0_test, X1_test, X2_test])

    loss_X0_phase2 = calculate_reconstruction_loss_in_batches(X0_test, decoded_X0_phase2)
    loss_X1_phase2 = calculate_reconstruction_loss_in_batches(X1_test, decoded_X1_phase2)
    loss_X2_phase2 = calculate_reconstruction_loss_in_batches(X2_test, decoded_X2)
    loss_X1_double_prime = calculate_reconstruction_loss_in_batches(X1_test, X1_double_prime)
    print(f"Phase 2 Reconstruction Loss - X0: {loss_X0_phase2:.4f}, X1: {loss_X1_phase2:.4f}, X2: {loss_X2_phase2:.4f}, X1_double_prime: {loss_X1_double_prime:.4f}")

    joint_representation = decoded_X0_phase2
    full_combined_representation = X1_double_prime

    # Flatten the joint representation
    joint_representation_flat = tf.reshape(joint_representation, [joint_representation.shape[0], -1])
    joint_representation_normalized = tf.nn.l2_normalize(joint_representation_flat, axis=1)

    print(f"Shape of full_combined_representation before reshaping: {full_combined_representation.shape}")
    print(f"Total elements in full_combined_representation: {tf.size(full_combined_representation).numpy()}")

    # Handle the `None` dimension in `full_combined_representation`
    if full_combined_representation.shape[1] is None:
        # Reduce the second dimension using mean pooling
        full_combined_representation_reduced = tf.reduce_mean(full_combined_representation, axis=1)
    else:
        full_combined_representation_reduced = full_combined_representation

    # Flatten the reduced tensor
    full_combined_representation_flat = tf.reshape(full_combined_representation_reduced, [full_combined_representation_reduced.shape[0], -1])

    # Align shapes for cosine similarity calculation
    min_dim = min(joint_representation_normalized.shape[1], full_combined_representation_flat.shape[1])
    joint_representation_normalized = joint_representation_normalized[:, :min_dim]
    full_combined_representation_flat = full_combined_representation_flat[:, :min_dim]

    # Calculate cosine similarity
    cosine_similarity = np.dot(joint_representation_normalized.numpy(), full_combined_representation_flat.numpy().T)
    print("Cosine Similarity:")
    print(cosine_similarity)
    
    # Flatten the cosine similarity matrix to calculate a single value
    cosine_similarity_flat = cosine_similarity.flatten()

    # Compute the mean cosine similarity
    mean_cosine_similarity = np.mean(cosine_similarity_flat)

    print(f"Mean Cosine Similarity: {mean_cosine_similarity}")

    # Save the .npy files for future use
    np.save(os.path.join(save_path, "joint_representation.npy"), joint_representation_normalized.numpy())
    np.save(os.path.join(save_path, "full_combined_representation.npy"), full_combined_representation_flat.numpy())

    # Save the models
    try:
        autoencoder_phase1.save(os.path.join(save_path, "autoencoder_phase1.h5"))
        autoencoder_phase2.save(os.path.join(save_path, "autoencoder_phase2.h5"))
        print("Models saved successfully.")
    except Exception as e:
        print(f"Error saving models: {e}")


if __name__ == "__main__":
    test_sequences = load_sequences_from_csv(TEST_BOOKS_CSV_PATH)
    word2vec_model = Word2Vec.load(WORD2VEC_MODEL_PATH)
    main(test_sequences, word2vec_model)
