#!/usr/bin/env python3
"""
Main script to run the complete PEFT fine-tuning pipeline for Mistral.
This script handles data processing, training, and provides easy configuration.
"""

import os
import sys
from pathlib import Path
import argparse
from config import get_config, get_default_config

def run_data_processing():
    """Run the data processing step."""
    print("="*60)
    print("STEP 1: Processing Documents")
    print("="*60)
    
    from convert_to_hf_dataset import DocumentProcessor
    
    processor = DocumentProcessor()
    examples = processor.process_all_documents()
    
    if not examples:
        print("No examples created. Check your documents.")
        return False
    
    print(f"Created {len(examples)} total examples")
    
    dataset = processor.create_dataset(examples)
    processor.save_dataset(dataset)
    
    print("Data processing completed successfully!")
    return True

def run_training(config_preset="medium"):
    """Run the training step."""
    print("="*60)
    print("STEP 2: Fine-tuning with PEFT")
    print("="*60)
    
    from peft_training_script import MistralPEFT Trainer, ModelConfig, LoRAConfig, TrainingConfig
    
    # Get configuration
    if config_preset == "default":
        config = get_default_config()
    else:
        config = get_config(config_preset)
    
    # Create trainer
    trainer = MistralPEFT Trainer(
        model_config=config.model_config,
        lora_config=config.lora_config,
        training_config=config.training_config
    )
    
    # Start training
    trainer.train()
    
    print("Training completed successfully!")
    return True

def run_inference():
    """Run inference to test the model."""
    print("="*60)
    print("STEP 3: Testing the Model")
    print("="*60)
    
    from inference_script import MistralInference
    
    inference = MistralInference()
    inference.load_model()
    
    # Test with a sample question
    test_question = "What are the key points of an employment contract?"
    response = inference.chat(test_question)
    
    print(f"Test Question: {test_question}")
    print(f"Model Response: {response}")
    
    return True

def main():
    """Main function to run the complete pipeline."""
    parser = argparse.ArgumentParser(description="Mistral PEFT Fine-tuning Pipeline")
    parser.add_argument("--step", choices=["data", "train", "inference", "all"], 
                       default="all", help="Which step to run")
    parser.add_argument("--config", choices=["small", "medium", "large", "default"], 
                       default="medium", help="Configuration preset")
    parser.add_argument("--skip-data", action="store_true", 
                       help="Skip data processing step")
    parser.add_argument("--skip-training", action="store_true", 
                       help="Skip training step")
    parser.add_argument("--skip-inference", action="store_true", 
                       help="Skip inference step")
    
    args = parser.parse_args()
    
    print("Mistral PEFT Fine-tuning Pipeline")
    print("="*60)
    print(f"Configuration: {args.config}")
    print(f"Step: {args.step}")
    print("="*60)
    
    success = True
    
    if args.step in ["data", "all"] and not args.skip_data:
        success = run_data_processing()
        if not success:
            print("Data processing failed!")
            return
    
    if args.step in ["train", "all"] and not args.skip_training:
        success = run_training(args.config)
        if not success:
            print("Training failed!")
            return
    
    if args.step in ["inference", "all"] and not args.skip_inference:
        success = run_inference()
        if not success:
            print("Inference failed!")
            return
    
    if success:
        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("Your fine-tuned Mistral model is ready to use!")
        print("Run 'python inference_script.py' to start chatting with your model.")

if __name__ == "__main__":
    main()
