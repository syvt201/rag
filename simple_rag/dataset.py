def load_dataset(dataset_file):
    dataset = []
    with open(dataset_file, 'r') as f:
        dataset = f.readlines()
        print(f"Loaded dataset {dataset_file}")
        return dataset
        