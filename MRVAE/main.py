import sys
import os
import json
from gensim.models import Word2Vec  

sys.path.append(os.path.join(os.path.dirname(__file__), 'code'))

from dataloader import load_images_from_folder, load_text_sequences
from train import train_phase1, train_phase2  # Updated train functions
from model_testing import main as test_model  # Import the main function from model_testing.py
import downstream1  
import downstream2
import downstream3

# Main function to orchestrate the pipeline
def main():
    # Step 1: Load training data
    train_folder_path = r'MRVAE/dataset/Train_Images'
    train_csv_file_path = r'MRVAE/dataset/train_books.csv'

    # Check if training images directory exists
    if not os.path.exists(train_folder_path):
        raise FileNotFoundError(f"Training images folder not found: {train_folder_path}")

    # Check if training CSV file exists
    if not os.path.exists(train_csv_file_path):
        raise FileNotFoundError(f"Training CSV file not found: {train_csv_file_path}")

    # Load training images
    train_images, train_image_paths = load_images_from_folder(train_folder_path)
    print(f"Total training images loaded: {len(train_images)}")
    print(f"Sample training image paths: {train_image_paths[:5]}")

    # Load training text sequences
    train_sequences = load_text_sequences(train_csv_file_path)
    print(f"Total training text sequences loaded: {len(train_sequences)}")

    # Step 2: Train Word2Vec model
    word2vec_model = Word2Vec(sentences=train_sequences, vector_size=300, window=5, min_count=1, workers=4)

    # Save the trained Word2Vec model
    word2vec_model_save_path = r'MRVAE/results/word2vec_model.model'
    word2vec_model.save(word2vec_model_save_path)
    print(f"Word2Vec model saved at {word2vec_model_save_path}")

    # Step 3: Train Phase 1 model
    train_results_phase1 = train_phase1(train_folder_path, train_sequences, word2vec_model)

    # Step 4: Train Phase 2 model
    train_results_phase2 = train_phase2(train_folder_path, train_sequences, word2vec_model)

    # Step 5: Load testing data
    test_folder_path = r'MRVAE/dataset/Test_Images'
    test_csv_file_path = r'MRVAE/dataset/test_books.csv'

    # Check if test images directory exists
    if not os.path.exists(test_folder_path):
        raise FileNotFoundError(f"Test images folder not found: {test_folder_path}")

    # Check if test CSV file exists
    if not os.path.exists(test_csv_file_path):
        raise FileNotFoundError(f"Test CSV file not found: {test_csv_file_path}")

    # Load test images
    test_images, test_image_paths = load_images_from_folder(test_folder_path)
    print(f"Total test images loaded: {len(test_images)}")
    print(f"Sample test image paths: {test_image_paths[:5]}")

    # Load test text sequences
    test_sequences = load_text_sequences(test_csv_file_path)
    print(f"Total test text sequences loaded: {len(test_sequences)}")

    # Step 6: Test the model
    test_results = test_model(test_sequences, word2vec_model)  # Pass images, sequences, and word2vec model to test_model

    # Step 7: Save results to JSON files
    os.makedirs('results', exist_ok=True)

    train_results_phase1_path = r'MRVAE/results/train_results_phase1.json'
    train_results_phase2_path = r'MRVAE/results/train_results_phase2.json'
    test_results_path = r'MRVAE/results/test_results.json'

    # Save Phase 1 results
    with open(train_results_phase1_path, 'w') as train_file:
        json.dump(train_results_phase1, train_file)
        print(f"Phase 1 results saved at {train_results_phase1_path}")

    # Save Phase 2 results
    with open(train_results_phase2_path, 'w') as train_file:
        json.dump(train_results_phase2, train_file)
        print(f"Phase 2 results saved at {train_results_phase2_path}")

    # Save Test results
    with open(test_results_path, 'w') as test_file:
        json.dump(test_results, test_file)
        print(f"Test results saved at {test_results_path}")

    print("Training and testing results saved.")

    # Step 8: Call downstream1.py for the regression task on ratings
    downstream1_results = downstream1.run_regression_task()  # Call the function from downstream1.py

    # Save the downstream1 results
    downstream1_results_path = r'MRVAE/results/downstream1_results.json'
    with open(downstream1_results_path, 'w') as downstream1_file:
        json.dump(downstream1_results, downstream1_file)
        print(f"Downstream1 results saved at {downstream1_results_path}")

    # Step 9: Call downstream2.py for the retrieval task    
    downstream2_results = downstream2.run_retrieval_task()  # Call the function from downstream2.py

    # Save the downstream2 results
    downstream2_results_path = r'MRVAE/results/downstream2_results.json'
    with open(downstream2_results_path, 'w') as downstream2_file:
        json.dump(downstream2_results, downstream2_file)
        print(f"Downstream2 results saved at {downstream2_results_path}")

    # Step 10: Call downstream3.py for classification task
    downstream3_results = downstream3.run_classification_task()  # Call the function from downstream3.py

    # Save the downstream3 results
    downstream3_results_path = r'MRVAE/results/downstream3_results.json'
    with open(downstream3_results_path, 'w') as downstream3_file:
        json.dump(downstream3_results, downstream3_file)
        print(f"Downstream3 results saved at {downstream3_results_path}")

if __name__ == "__main__":
    main()
