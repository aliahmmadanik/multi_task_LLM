# main.py
import torch
import os
import argparse
from torch.utils.data import DataLoader
from data.dataset_downloader import DatasetDownloader
from data.data_cleaner import DataCleaner
from data.tokenizer import CustomTokenizer
from model.transformer import MultiTaskTransformer
from model.configs import ModelConfig
from training.trainer import MultiTaskTrainer
from inference.inference_engine import InferenceEngine
from evaluation.evaluator import ModelEvaluator
from utils.wandb_logger import WandbLogger
import json

def main():
    """Main execution script for multi-task LLM project"""
    
    parser = argparse.ArgumentParser(description="Multi-task LLM Training and Evaluation")
    parser.add_argument("--model_size", choices=["1B", "3B", "7B"], default="1B", 
                       help="Model size configuration")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Training batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--save_dir", type=str, default="./saved_models", help="Model save directory")
    parser.add_argument("--data_dir", type=str, default="./datasets", help="Dataset directory")
    parser.add_argument("--skip_download", action="store_true", help="Skip dataset download")
    parser.add_argument("--skip_training", action="store_true", help="Skip training phase")
    parser.add_argument("--wandb_project", type=str, default="multitask-llm", help="WandB project name")
    
    args = parser.parse_args()
    
    print("🚀 Starting Multi-task LLM Project")
    print("=" * 50)
    
    # Configuration
    config = {
        'model_size': args.model_size,
        'num_epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'save_dir': args.save_dir,
        'data_dir': args.data_dir,
        'project_name': args.wandb_project,
        'max_length': 2048,
        'weight_decay': 0.01,
        'lm_weight': 1.0,
        'task_weight': 0.1,
        'load_balancing_weight': 0.01,
        'save_every': 2
    }
    
    # Create directories
    os.makedirs(config['save_dir'], exist_ok=True)
    os.makedirs(config['data_dir'], exist_ok=True)
    
    # Initialize logging
    logger = WandbLogger(project_name=config['project_name'])
    
    try:
        # Step 1: Download and prepare datasets
        if not args.skip_download:
            print("\n📥 Step 1: Downloading datasets...")
            downloader = DatasetDownloader(config['data_dir'])
            raw_dataset = downloader.download_all_datasets()
            
            # Clean dataset
            print("\n🧹 Step 2: Cleaning dataset...")
            cleaner = DataCleaner()
            cleaned_dataset = cleaner.clean_dataset(raw_dataset)
            
            # Save cleaned dataset
            cleaned_dataset.save_to_disk(os.path.join(config['data_dir'], "cleaned_dataset"))
        else:
            print("\n📂 Loading existing cleaned dataset...")
            from datasets import load_from_disk
            cleaned_dataset = load_from_disk(os.path.join(config['data_dir'], "cleaned_dataset"))
        
        # Step 3: Initialize tokenizer
        print("\n🔤 Step 3: Setting up tokenizer...")
        tokenizer = CustomTokenizer()
        tokenizer.save(os.path.join(config['save_dir'], "tokenizer.json"))
        
        # Tokenize dataset
        print("Tokenizing dataset...")
        tokenized_dataset = tokenizer.tokenize_dataset(cleaned_dataset, max_length=config['max_length'])
        
        # Train multiple model sizes
        model_configs = {
            "1B": ModelConfig.get_1b_config(),
            "3B": ModelConfig.get_3b_config(), 
            "7B": ModelConfig.get_7b_config()
        }
        
        # Train selected model size
        model_config = model_configs[args.model_size]
        model_config.vocab_size = tokenizer.vocab_size
        
        print(f"\n🤖 Step 4: Initializing {args.model_size} model...")
        model = MultiTaskTransformer(model_config)
        
        print(f"Model Parameters: {model.get_num_params():,}")
        
        if not args.skip_training:
            # Step 5: Training with unsupervised learning
            print(f"\n🎓 Step 5: Training {args.model_size} model with unsupervised learning...")
            
            # Split dataset
            from datasets import Dataset
            if not isinstance(tokenized_dataset, Dataset):
                raise TypeError("tokenized_dataset is not of type Dataset")
            train_size = int(0.9 * len(tokenized_dataset))
            val_size = len(tokenized_dataset) - train_size
            train_dataset, val_dataset = torch.utils.data.random_split( # type: ignore
                tokenized_dataset, [train_size, val_size]
            )
            
            # Create data loaders
            train_dataloader = DataLoader(
                train_dataset, 
                batch_size=config['batch_size'], 
                shuffle=True,
                num_workers=4 if torch.cuda.is_available() else 0
            )
            
            val_dataloader = DataLoader(
                val_dataset, 
                batch_size=config['batch_size'], 
                shuffle=False,
                num_workers=4 if torch.cuda.is_available() else 0
            )
            
            # Initialize trainer
            trainer = MultiTaskTrainer(model, config)
            
            # Log model architecture
            logger.initialize(config, run_name=f"multitask-llm-{args.model_size}")
            logger.log_model_architecture(model, "multitask_transformer")
            
            # Train model - This uses unsupervised learning on the text data
            # The comment below indicates this is unsupervised learning
            """
            Unsupervised Learning: The model learns to predict the next token in sequences
            without explicit supervision. This is the standard approach for language model
            pre-training, where the model learns from the statistical patterns in text.
            """
            trainer.train(
                train_dataloader=train_dataloader,
                val_dataloader=val_dataloader,
                num_epochs=config['num_epochs'],
                save_dir=os.path.join(config['save_dir'], f"model_{args.model_size}")
            )
            
            print(f"✅ Training completed! Model saved to {config['save_dir']}")
        
        # Step 6: Load trained model and test
        print(f"\n📤 Step 6: Loading trained {args.model_size} model for inference...")
        
        model_path = os.path.join(config['save_dir'], f"model_{args.model_size}", "final_model")
        if os.path.exists(model_path):
            trained_model = MultiTaskTransformer.from_pretrained(model_path)
        else:
            print("⚠️  Trained model not found, using initialized model")
            trained_model = model
        
        # Step 7: Initialize inference engine
        print("\n🔮 Step 7: Setting up inference engine...")
        inference_engine = InferenceEngine(trained_model, tokenizer)
        
        # Step 8: Test the model
        print("\n🧪 Step 8: Testing model capabilities...")
        test_examples = {
            "Math": "What is 15 * 7 + 23?",
            "Code": "Write a Python function to calculate the factorial of a number",
            "Conversation": "Hello! How are you doing today?",
            "Summarization": "Summarize: Artificial intelligence is rapidly advancing and transforming various industries. Machine learning algorithms are becoming more sophisticated and capable of handling complex tasks. This technological revolution is creating new opportunities while also raising important questions about the future of work and society.",
            "General": "What causes seasons on Earth?"
        }
        
        print("\n🎯 Model Test Results:")
        print("-" * 60)
        
        for task_type, prompt in test_examples.items():
            print(f"\n{task_type} Task:")
            print(f"Input: {prompt}")
            
            result = inference_engine.generate_response(prompt, max_length=150)
            print(f"Output: {result['response']}")
            print(f"Detected Task: {result['detected_task']} (Confidence: {result['confidence']:.2%})")
            print(f"Tokens Generated: {result['tokens_generated']}")
        
        # Step 9: Comprehensive evaluation
        print(f"\n📊 Step 9: Running comprehensive evaluation...")
        evaluator = ModelEvaluator(inference_engine, f"MultiTaskLLM-{args.model_size}")
        
        # Run full evaluation
        evaluation_results = evaluator.run_full_evaluation()
        
        # Generate evaluation report
        eval_dir = os.path.join(config['save_dir'], f"evaluation_{args.model_size}")
        evaluator.generate_evaluation_report(evaluation_results, eval_dir)
        
        # Benchmark inference speed
        print("\n⚡ Step 10: Benchmarking inference speed...")
        speed_results = evaluator.benchmark_inference_speed()
        
        print(f"Average time per prompt: {speed_results['avg_time_per_prompt']:.2f}s")
        print(f"Tokens per second: {speed_results['tokens_per_second']:.1f}")
        
        # Log final evaluation results
        if logger.is_initialized:
            logger.log_evaluation_results(evaluation_results)
            logger.log({
                "inference_speed/avg_time_per_prompt": speed_results['avg_time_per_prompt'],
                "inference_speed/tokens_per_second": speed_results['tokens_per_second']
            })
        
        # Step 11: Save comprehensive results
        print("\n💾 Step 11: Saving comprehensive results...")
        
        final_results = {
            'model_config': model_config.to_dict(),
            'training_config': config,
            'evaluation_results': evaluation_results,
            'speed_benchmark': speed_results,
            'model_info': inference_engine.get_model_info()
        }
        
        results_path = os.path.join(config['save_dir'], f"comprehensive_results_{args.model_size}.json")
        with open(results_path, 'w') as f:
            json.dump(final_results, f, indent=2, default=str)
        
        print(f"✅ All results saved to: {results_path}")
        
        # Interactive demo
        print(f"\n🎮 Interactive Demo Available!")
        print("You can now interact with your model:")
        print("Example usage:")
        print(f"  result = inference_engine.generate_response('Your prompt here')")
        print(f"  print(result['response'])")
        
        # Save artifacts to wandb
        if logger.is_initialized:
            artifact_files = [
                results_path,
                os.path.join(config['save_dir'], "tokenizer.json")
            ]
            
            # Add model files if they exist
            if os.path.exists(model_path):
                artifact_files.extend([
                    os.path.join(model_path, "pytorch_model.bin"),
                    os.path.join(model_path, "config.json")
                ])
            
            logger.save_artifacts(artifact_files, f"multitask-llm-{args.model_size}")
        
        print("\n🎉 Multi-task LLM project completed successfully!")
        print("=" * 60)
        
        # Return for potential programmatic use
        return {
            'model': trained_model,
            'tokenizer': tokenizer,
            'inference_engine': inference_engine,
            'evaluation_results': evaluation_results,
            'config': config
        }
        
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    finally:
        # Clean up wandb
        if logger.is_initialized:
            logger.finish()

def demo_model_capabilities():
    """Run a demo of the model capabilities"""
    print("\n🎮 Demo Mode: Testing Model Capabilities")
    print("=" * 50)
    
    # This function can be called to demonstrate the model
    # after training is complete
    pass

if __name__ == "__main__":
    # Run main training and evaluation pipeline
    results = main()
    
    if results:
        print("\n📋 Project Summary:")
        print(f"Model: {results['config']['model_size']} parameters")
        print(f"Overall Score: {results['evaluation_results']['overall']['composite_score']:.2%}")
        print(f"Best Task: {results['evaluation_results']['overall']['strongest_task']}")
        print(f"Model Info: {results['inference_engine'].get_model_info()}")
