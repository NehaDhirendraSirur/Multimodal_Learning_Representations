import os
import cv2
import numpy as np
from keras.utils import load_img, img_to_array
from gensim.models import Word2Vec

# Function to load a single image and normalize it
def load_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Warning: Image at {image_path} could not be loaded.")
        return None
    img = cv2.resize(img, (256, 256))  # Resize the image
    img = img / 255.0  # Normalize the image to [0, 1]
    return img

# Function to load all images from a directory
def load_images_from_folder(folder):
    # Debugging: Print the folder path
    print(f"Loading images from folder: {folder}")
    
    # Check if the folder exists
    if not os.path.exists(folder):
        raise ValueError(f"Folder path does not exist: {folder}")
    
    images = []
    image_paths = []  # Initialize an empty list to store image paths
    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        img = load_img(img_path, target_size=(256, 256))  # Resize image
        img_array = img_to_array(img) / 255.0  # Normalize pixel values
        images.append(img_array)
        image_paths.append(img_path)  # Save the path for reference
    return np.array(images), image_paths

# Function to process text sequences into embeddings
def process_text_sequences(sequences, word2vec_model, word_embedding_dim=300):
    word_embedding_matrix = np.zeros((len(sequences), word_embedding_dim))
    
    # Generate word embeddings for each sequence
    for i, seq in enumerate(sequences):
        for word in seq:
            if word in word2vec_model.wv:
                word_embedding_matrix[i] += word2vec_model.wv[word]
    
    # Normalize the word embeddings for better performance
    epsilon = 1e-8  # Small value to prevent division by zero
    word_embedding_matrix /= (np.linalg.norm(word_embedding_matrix, axis=1, keepdims=True) + epsilon)
    
    return word_embedding_matrix

# Function to load and process text sequences from a file
def load_text_sequences(file_path):
    sequences = []
    with open(file_path, 'r', encoding='utf-8') as f:  # Specify utf-8 encoding
        for line in f:
            # Each line represents a sequence of words
            sequences.append(line.strip().split())
    return sequences

# Function to save text sequences into a file for future use
def save_text_sequences(sequences, file_path):
    with open(file_path, 'w', encoding='utf-8') as f:
        for sequence in sequences:
            f.write(' '.join(sequence) + '\n')  # Write each sequence as a line in the file

# Main execution starts here

# Step 1: Load images
folder_path = r'MRVAE/dataset/Train_Images'.strip()  # Strip whitespace and ensure valid path
print(f"Training images folder path: {folder_path}")
images, image_paths = load_images_from_folder(folder_path)

# Sanity check: Print the number of images loaded and a few image paths
print(f"Total images loaded: {len(images)}")
print("Sample image paths:", image_paths[:5])

# Step 2: Load text sequences from the CSV file
csv_file_path = r'MRVAE/dataset/train_books.csv'.strip()  # Strip whitespace
print(f"Text sequences file path: {csv_file_path}")
sequences = load_text_sequences(csv_file_path)

# Sanity check: Print the first few sequences
print(f"Total sequences loaded: {len(sequences)}")
print("Sample sequences:", sequences[:5])

# Step 3: Save text sequences into a txt file for future use
sequences_txt_save_path = r'MRVAE/results/text_sequences.txt'
save_text_sequences(sequences, sequences_txt_save_path)

print(f"Text sequences saved at {sequences_txt_save_path}")

# Step 4: Train a Word2Vec model
word2vec_model = Word2Vec(sentences=sequences, vector_size=300, window=5, min_count=1, workers=4)

# Save the Word2Vec model
word2vec_model_save_path = r'MRVAE/results/word2vec_model.model'
word2vec_model.save(word2vec_model_save_path)  # Saving the model to disk

print(f"Word2Vec model saved at {word2vec_model_save_path}")

# Step 5: Process the text sequences into word embeddings
word_embeddings = process_text_sequences(sequences, word2vec_model)

# Sanity check: Print the shape of the word embedding matrix
print(f"Word embedding matrix shape: {word_embeddings.shape}")
