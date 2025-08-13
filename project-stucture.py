import os

# Updated project structure
project_structure = {
    "data": [
        "__init__.py",
        "dataset_downloader.py",
        "data_cleaner.py",
        "tokenizer.py"
    ],
    "model": [
        "__init__.py",
        "transformer.py",
        "rope.py",
        "moe.py",
        "configs.py"
    ],
    "training": [
        "__init__.py",
        "trainer.py",
        "loss.py"
    ],
    "inference": [
        "__init__.py",
        "task_detector.py",
        "inference_engine.py"
    ],
    "evaluation": [
        "__init__.py",
        "evaluator.py",
        "benchmarks.py"
    ],
    "utils": [
        "__init__.py",
        "wandb_logger.py"
    ],
    ".": [
        "requirements.txt",
        "main.py",
        "README.md"
    ]
}

def create_project_structure(base_path="."):
    for folder, files in project_structure.items():
        folder_path = os.path.join(base_path, folder)
        if folder != ".":
            os.makedirs(folder_path, exist_ok=True)
        else:
            folder_path = base_path

        for file_name in files:
            file_path = os.path.join(folder_path, file_name)
            if not os.path.exists(file_path):
                with open(file_path, "w") as f:
                    f.write(f"# {file_name}\n")

    print("Updated project structure created successfully.")

if __name__ == "__main__":
    create_project_structure()
