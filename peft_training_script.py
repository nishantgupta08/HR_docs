#!/usr/bin/env python3
"""
PEFT Fine-tuning Script for Mistral Model
Fine-tunes Mistral using LoRA (Low-Rank Adaptation) for causal language modeling.
"""

import os
import json
import torch
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel,
    prepare_model_for_kbit_training
)
from datasets import load_from_disk, Dataset
import wandb
from accelerate import Accelerator

@dataclass
class ModelConfig:
    """Configuration for the model and training."""
    model_name: str = "mistralai/Mistral-7B-v0.1"
    max_length: int = 2048
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    use_nested_quant: bool = False

@dataclass
class LoRAConfig:
    """Configuration for LoRA parameters."""
    r: int = 16
    lora_alpha: int = 32
    target_modules: list = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    lora_dropout: float = 0.1
    bias: str = "none"
    task_type: str = "CAUSAL_LM"

@dataclass
class TrainingConfig:
    """Configuration for training parameters."""
    output_dir: str = "peft_model"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    fp16: bool = True
    dataloader_pin_memory: bool = False
    remove_unused_columns: bool = False
    report_to: str = "wandb"
    run_name: str = "mistral-peft-finetune"

class MistralPEFTTrainer:
    """Main class for PEFT fine-tuning of Mistral model."""
    
    def __init__(self, model_config: ModelConfig, lora_config: LoRAConfig, training_config: TrainingConfig):
        self.model_config = model_config
        self.lora_config = lora_config
        self.training_config = training_config
        self.tokenizer = None
        self.model = None
        self.peft_model = None
        self.accelerator = Accelerator()
        
    def setup_tokenizer(self):
        """Initialize and configure the tokenizer."""
        print(f"Loading tokenizer: {self.model_config.model_name}")
        import pdb; pdb.set_trace()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_config.model_name)
        # Mahima: Tokenizer initialized as present in the mistral model
        # Add padding token if it doesn't exist
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Set padding side to left for causal LM
        self.tokenizer.padding_side = "left"
        
        print("Tokenizer configured successfully")
    
    def setup_model(self):
        """Initialize and configure the model with quantization."""
        print(f"Loading model: {self.model_config.model_name}")
        
        # Configure quantization if using 4-bit
        if self.model_config.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=self.model_config.bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=getattr(torch, self.model_config.bnb_4bit_compute_dtype),
                bnb_4bit_use_double_quant=self.model_config.use_nested_quant,
            )
        else:
            bnb_config = None
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_config.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16 if self.model_config.use_4bit else torch.float32
        )
        
        # Prepare model for k-bit training
        if self.model_config.use_4bit:
            self.model = prepare_model_for_kbit_training(self.model)
        
        print("Model loaded successfully")
    
    def setup_peft(self):
        """Configure and apply LoRA to the model."""
        print("Setting up LoRA configuration...")
        
        # Create LoRA config
        peft_config = LoraConfig(
            r=self.lora_config.r,
            lora_alpha=self.lora_config.lora_alpha,
            target_modules=self.lora_config.target_modules,
            lora_dropout=self.lora_config.lora_dropout,
            bias=self.lora_config.bias,
            task_type=TaskType.CAUSAL_LM,
        )
        
        # Apply LoRA to model
        self.peft_model = get_peft_model(self.model, peft_config)
        
        # Print trainable parameters
        self.peft_model.print_trainable_parameters()
        
        print("LoRA configuration applied successfully")
    
    def load_dataset(self, dataset_path: str = "hf_dataset") -> Dataset:
        """Load the preprocessed dataset."""
        print(f"Loading dataset from: {dataset_path}")
        
        if not Path(dataset_path).exists():
            raise FileNotFoundError(f"Dataset not found at {dataset_path}. Run convert_to_hf_dataset.py first.")
        
        dataset = load_from_disk(dataset_path)
        print(f"Dataset loaded: {len(dataset['train'])} train, {len(dataset['validation'])} validation examples")
        
        return dataset
    
    def preprocess_function(self, examples):
        """Preprocess the dataset for causal language modeling."""
        # Tokenize the text
        model_inputs = self.tokenizer(
            examples["text"],
            max_length=self.model_config.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        
        # For causal LM, labels are the same as input_ids
        model_inputs["labels"] = model_inputs["input_ids"].clone()
        
        return model_inputs
    
    def setup_data_collator(self):
        """Setup data collator for language modeling."""
        return DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,  # We're doing causal LM, not masked LM
        )
    
    def setup_training_args(self):
        """Setup training arguments."""
        return TrainingArguments(
            output_dir=self.training_config.output_dir,
            num_train_epochs=self.training_config.num_train_epochs,
            per_device_train_batch_size=self.training_config.per_device_train_batch_size,
            per_device_eval_batch_size=self.training_config.per_device_eval_batch_size,
            gradient_accumulation_steps=self.training_config.gradient_accumulation_steps,
            learning_rate=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
            warmup_ratio=self.training_config.warmup_ratio,
            logging_steps=self.training_config.logging_steps,
            save_steps=self.training_config.save_steps,
            eval_steps=self.training_config.eval_steps,
            save_total_limit=self.training_config.save_total_limit,
            load_best_model_at_end=self.training_config.load_best_model_at_end,
            metric_for_best_model=self.training_config.metric_for_best_model,
            greater_is_better=self.training_config.greater_is_better,
            fp16=self.training_config.fp16,
            dataloader_pin_memory=self.training_config.dataloader_pin_memory,
            remove_unused_columns=self.training_config.remove_unused_columns,
            report_to=self.training_config.report_to,
            run_name=self.training_config.run_name,
            evaluation_strategy="steps",
            save_strategy="steps",
            logging_dir=f"{self.training_config.output_dir}/logs",
        )
    
    def train(self, dataset_path: str = "hf_dataset"):
        """Main training function."""
        print("Starting PEFT fine-tuning...")
        
        # Initialize wandb if reporting is enabled
        if self.training_config.report_to == "wandb":
            wandb.init(
                project="mistral-peft-finetune",
                name=self.training_config.run_name,
                config={
                    "model_name": self.model_config.model_name,
                    "max_length": self.model_config.max_length,
                    "lora_r": self.lora_config.r,
                    "lora_alpha": self.lora_config.lora_alpha,
                    "learning_rate": self.training_config.learning_rate,
                    "batch_size": self.training_config.per_device_train_batch_size,
                }
            )
        
        # Setup components
        self.setup_tokenizer()
        self.setup_model()
        self.setup_peft()
        
        # Load and preprocess dataset
        dataset = self.load_dataset(dataset_path)
        
        # Preprocess the dataset
        print("Preprocessing dataset...")
        train_dataset = dataset["train"].map(
            self.preprocess_function,
            batched=True,
            remove_columns=dataset["train"].column_names
        )
        eval_dataset = dataset["validation"].map(
            self.preprocess_function,
            batched=True,
            remove_columns=dataset["validation"].column_names
        )
        
        # Setup data collator
        data_collator = self.setup_data_collator()
        
        # Setup training arguments
        training_args = self.setup_training_args()
        
        # Initialize trainer
        trainer = Trainer(
            model=self.peft_model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
        )
        
        # Start training
        print("Starting training...")
        trainer.train()
        
        # Save the final model
        print("Saving final model...")
        trainer.save_model()
        
        # Save LoRA adapter
        self.peft_model.save_pretrained(self.training_config.output_dir)
        self.tokenizer.save_pretrained(self.training_config.output_dir)
        
        print(f"Training completed! Model saved to {self.training_config.output_dir}")
        
        # Close wandb if it was initialized
        if self.training_config.report_to == "wandb":
            wandb.finish()

def main():
    """Main function to run the training."""
    # Configuration
    model_config = ModelConfig(
        model_name="mistralai/Mistral-7B-v0.1",
        max_length=2048,
        use_4bit=True,
        bnb_4bit_compute_dtype="float16",
        bnb_4bit_quant_type="nf4",
        use_nested_quant=False
    )
    
    lora_config = LoRAConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.1,
        bias="none"
    )
    
    training_config = TrainingConfig(
        output_dir="peft_model",
        num_train_epochs=3,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_steps=10,
        save_steps=500,
        eval_steps=500,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        report_to="wandb",
        run_name="mistral-peft-finetune"
    )
    
    # Initialize trainer
    trainer = MistralPEFTTrainer(  # pyright: ignore[reportUndefinedVariable]
        model_config=model_config,
        lora_config=lora_config,
        training_config=training_config
    )
    
    # Start training
    trainer.train()

if __name__ == "__main__":
    main()
