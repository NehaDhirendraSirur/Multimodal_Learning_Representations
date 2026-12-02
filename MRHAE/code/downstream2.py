import os
import numpy as np
import json
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
import pandas as pd

def preprocess_representation(representation):
    # Flatten the 4D tensor to 2D (n_samples, flattened_features)
    if len(representation.shape) == 4:  # Shape: (n_samples, height, width, channels)
        n_samples = representation.shape[0]
        return representation.reshape(n_samples, -1)  # Flatten to (n_samples, height * width * channels)
    elif len(representation.shape) == 3:  # Shape: (n_samples, 1, features)
        return representation.squeeze(axis=1)  # Remove the singleton dimension
    else:
        return representation  # Already 2D

def run_retrieval_task():
    # Step 1: Load representations (paths updated)
    joint_representation_path = r'MRHAE\results\joint_representation.npy'
    full_combined_representation_path = r'MRHAE\results\full_combined_representation.npy'
    
    joint_representation = np.load(joint_representation_path)
    full_combined_representation = np.load(full_combined_representation_path)
    
    print(f"Loaded joint representation from {joint_representation_path} with shape {joint_representation.shape}")
    print(f"Loaded full combined representation from {full_combined_representation_path} with shape {full_combined_representation.shape}")
    
    # Preprocess representations
    joint_representation = preprocess_representation(joint_representation)
    full_combined_representation = preprocess_representation(full_combined_representation)
    
    print(f"Preprocessed joint representation to shape {joint_representation.shape}")
    print(f"Preprocessed full combined representation to shape {full_combined_representation.shape}")
    
    # Step 2: Load paired data (text and images)
    paired_data_path = r'MRHAE\dataset\test_books.csv'
    test_images_folder = r'MRHAE\dataset\Test_Images'

    try:
        paired_data_df = pd.read_csv(paired_data_path, encoding='utf-8')
        paired_data_df['image_id'] = [
            os.path.splitext(image)[0] for image in sorted(os.listdir(test_images_folder))
        ]
        
        image_ids = paired_data_df['image_id'].tolist()
        texts = paired_data_df['Description'].tolist()  # Assuming the column is 'Description'
    except UnicodeDecodeError:
        print(f"UnicodeDecodeError: Could not read the file {paired_data_path}. Please check the encoding.")
        return
    except Exception as e:
        print(f"Error reading {paired_data_path}: {e}")
        return

    # Retrieval function
    def perform_retrieval(representation, mode_name):
        results = defaultdict(list)
        print(f"Performing retrieval for {mode_name}...")

        # Image-to-Text Retrieval
        for i, image_rep in enumerate(representation):
            similarities = cosine_similarity([image_rep], representation)[0]
            ranked_indices = np.argsort(similarities)[::-1]
            retrieved_texts = [texts[idx] for idx in ranked_indices[:10]]

            results['image_to_text'].append({
                'query_image': image_ids[i],
                'retrieved_texts': retrieved_texts,
                'ranked_similarities': similarities[ranked_indices[:10]].tolist()
            })

        # Text-to-Image Retrieval
        for j, text_rep in enumerate(representation):
            similarities = cosine_similarity([text_rep], representation)[0]
            ranked_indices = np.argsort(similarities)[::-1]
            retrieved_images = [image_ids[idx] for idx in ranked_indices[:10]]

            results['text_to_image'].append({
                'query_text': texts[j],
                'retrieved_images': retrieved_images,
                'ranked_similarities': similarities[ranked_indices[:10]].tolist()
            })

        # Calculate Recall@k and Precision@k
        def calculate_recall_at_k(retrieval_results, k=10):
            return sum(1 for res in retrieval_results if res['retrieved_texts'][0] in res['retrieved_texts'][:k]) / len(retrieval_results)

        def calculate_precision_at_k(retrieval_results, k=10):
            return np.mean([len([text for text in res['retrieved_texts'][:k] if text in res['retrieved_texts'][:k]]) / k
                            for res in retrieval_results])

        results['metrics'] = {
            'Recall@10': calculate_recall_at_k(results['image_to_text'], k=10),
            'Precision@10': calculate_precision_at_k(results['image_to_text'], k=10)
        }

        print(f"Metrics for {mode_name}: {results['metrics']}")
        return results

    # Step 3: Perform retrieval for both representations
    joint_results = perform_retrieval(joint_representation, "Joint Representation")
    full_combined_results = perform_retrieval(full_combined_representation, "Full Combined Representation")
    
    # Example: Display the text description retrieved for a specific image_id (e.g., image_id 'image_1')
    specific_image_id = 'image_1'  # Change to any image ID you want to examine
    for result in joint_results['image_to_text']:
        if result['query_image'] == specific_image_id:
            print(f"Text descriptions retrieved for image ID {specific_image_id}: {result['retrieved_texts']}")  # Adjust to your context
            break

    # Return combined results
    return {
        "joint_representation_results": joint_results,
        "full_combined_representation_results": full_combined_results
    }

if __name__ == '__main__':
    results = run_retrieval_task()
    results_path = r'MRHAE\results\downstream2_results.json'
    with open(results_path, 'w') as file:
        json.dump(results, file)
    print(f"Retrieval results saved to {results_path}")
