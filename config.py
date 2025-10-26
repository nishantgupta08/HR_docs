#!/usr/bin/env python3
"""
Configuration file for Mistral PEFT fine-tuning
Contains all configurable parameters for model, training, and LoRA.
"""

from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class ModelConfig:
    """Configuration for the base model."""
    model_name: str = "mistralai/Mistral-7B-v0.1"
    max_length: int = 2048
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    use_nested_quant: bool = False
    trust_remote_code: bool = True
    device_map: str = "auto"

@dataclass
class LoRAConfig:
    """Configuration for LoRA (Low-Rank Adaptation) parameters."""
    r: int = 16
    lora_alpha: int = 32
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", 
        "gate_proj", "up_proj", "down_proj"
    ])
    lora_dropout: float = 0.1
    bias: str = "none"
    task_type: str = "CAUSAL_LM"

@dataclass
class TrainingConfig:
    """Configuration for training parameters."""
    # Output and logging
    output_dir: str = "peft_model"
    logging_dir: str = "peft_model/logs"
    run_name: str = "mistral-peft-finetune"
    report_to: str = "wandb"  # "wandb", "tensorboard", or "none"
    
    # Training parameters
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    
    # Evaluation and saving
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    
    # Performance optimizations
    fp16: bool = True
    dataloader_pin_memory: bool = False
    remove_unused_columns: bool = False
    dataloader_num_workers: int = 0
    
    # Evaluation strategy
    evaluation_strategy: str = "steps"
    save_strategy: str = "steps"

@dataclass
class DataConfig:
    """Configuration for data processing."""
    dataset_path: str = "hf_dataset"
    data_dir: str = "data"
    max_length: int = 2048
    train_split: float = 0.9
    validation_split: float = 0.1
    test_split: float = 0.0

@dataclass
class InferenceConfig:
    """Configuration for inference."""
    model_path: str = "peft_model"
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    pad_token_id: Optional[int] = None

# Default configurations
DEFAULT_MODEL_CONFIG = ModelConfig()
DEFAULT_LORA_CONFIG = LoRAConfig()
DEFAULT_TRAINING_CONFIG = TrainingConfig()
DEFAULT_DATA_CONFIG = DataConfig()
DEFAULT_INFERENCE_CONFIG = InferenceConfig()

# Configuration presets for different scenarios
@dataclass
class ConfigPreset:
    """Preset configurations for different use cases."""
    name: str
    model_config: ModelConfig
    lora_config: LoRAConfig
    training_config: TrainingConfig
    data_config: DataConfig
    inference_config: InferenceConfig

# Preset configurations
PRESETS = {
    "small": ConfigPreset(
        name="small",
        model_config=ModelConfig(
            model_name="mistralai/Mistral-7B-v0.1",
            max_length=1024,
            use_4bit=True
        ),
        lora_config=LoRAConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
        ),
        training_config=TrainingConfig(
            num_train_epochs=2,
            per_device_train_batch_size=2,
            learning_rate=3e-4,
            output_dir="peft_model_small"
        ),
        data_config=DataConfig(max_length=1024),
        inference_config=InferenceConfig(max_new_tokens=256)
    ),
    
    "medium": ConfigPreset(
        name="medium",
        model_config=ModelConfig(
            model_name="mistralai/Mistral-7B-v0.1",
            max_length=2048,
            use_4bit=True
        ),
        lora_config=LoRAConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        ),
        training_config=TrainingConfig(
            num_train_epochs=3,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            output_dir="peft_model_medium"
        ),
        data_config=DataConfig(max_length=2048),
        inference_config=InferenceConfig(max_new_tokens=512)
    ),
    
    "large": ConfigPreset(
        name="large",
        model_config=ModelConfig(
            model_name="mistralai/Mistral-7B-v0.1",
            max_length=4096,
            use_4bit=True
        ),
        lora_config=LoRAConfig(
            r=32,
            lora_alpha=64,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        ),
        training_config=TrainingConfig(
            num_train_epochs=5,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=1e-4,
            output_dir="peft_model_large"
        ),
        data_config=DataConfig(max_length=4096),
        inference_config=InferenceConfig(max_new_tokens=1024)
    )
}

def get_config(preset: str = "medium") -> ConfigPreset:
    """Get a configuration preset."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset: {preset}. Available presets: {list(PRESETS.keys())}")
    return PRESETS[preset]

def get_default_config() -> ConfigPreset:
    """Get the default configuration."""
    return ConfigPreset(
        name="default",
        model_config=DEFAULT_MODEL_CONFIG,
        lora_config=DEFAULT_LORA_CONFIG,
        training_config=DEFAULT_TRAINING_CONFIG,
        data_config=DEFAULT_DATA_CONFIG,
        inference_config=DEFAULT_INFERENCE_CONFIG
    )
