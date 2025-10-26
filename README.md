# Mistral PEFT Fine-tuning for Causal Language Modeling

This project fine-tunes a Mistral model using PEFT (Parameter Efficient Fine-Tuning) with LoRA (Low-Rank Adaptation) for causal language modeling on document collections.

## Features

- **Document Processing**: Extracts text from Word documents using `python-docx`
- **Causal Language Modeling**: Creates continuous text sequences for CLM training
- **PEFT Integration**: Uses LoRA for efficient fine-tuning with minimal parameters
- **Hugging Face Integration**: Uses `datasets` library for dataset management
- **Quantization Support**: 4-bit quantization for memory efficiency
- **Interactive Inference**: Chat interface for testing the fine-tuned model

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Quick Start (Recommended)

```bash
# Run the complete pipeline
python run_training.py --step all --config medium
```

### Step-by-Step Usage

#### 1. Convert Documents to Hugging Face Dataset

```bash
python convert_to_hf_dataset.py
```

This will:
- Process all `.docx` files in the `data/` directory
- Extract text content and create continuous text sequences for CLM
- Save the dataset in Hugging Face format to `hf_dataset/`
- Create train/validation splits (90/10)

#### 2. Fine-tune with PEFT

```bash
python peft_training_script.py
```

This will:
- Load the converted dataset
- Apply LoRA (Low-Rank Adaptation) to the base model
- Train the model with parameter-efficient fine-tuning for causal language modeling
- Save the fine-tuned model to `peft_model/`

#### 3. Test the Model

```bash
python inference_script.py --mode interactive
```

## Dataset Format

The converted dataset is optimized for causal language modeling and includes:

- `text`: Continuous text sequences from documents
- Document chunks with overlapping context for better learning
- Clean, processed text ready for tokenization

Example:
```json
{
  "text": "Document: Basic-Employment-Contract-With-Restrictive-Covenants-Offer-Letter.docx\n\nThe employee shall work 40 hours per week. The employee agrees to maintain confidentiality..."
}
```

## Configuration

### Configuration Presets
The project includes several configuration presets:

- **Small**: Fast training, lower memory usage
- **Medium**: Balanced performance and memory (default)
- **Large**: Best performance, higher memory usage

```bash
# Use different configurations
python run_training.py --config small    # For limited resources
python run_training.py --config medium   # Default balanced setup
python run_training.py --config large    # For maximum performance
```

### LoRA Configuration
Key LoRA parameters (adjustable in `config.py`):
- `r`: Rank of adaptation (8-32)
- `lora_alpha`: LoRA scaling parameter (16-64)
- `lora_dropout`: Dropout rate (0.1)
- `target_modules`: Which layers to adapt

## Output Structure

```
Lora/
├── data/                          # Original Word documents
├── hf_dataset/                    # Converted Hugging Face dataset
│   ├── train/                     # Training split
│   ├── validation/                # Validation split
│   └── metadata.json              # Dataset metadata
├── peft_model/                     # Fine-tuned model (after training)
│   ├── adapter_model.bin         # LoRA weights
│   ├── adapter_config.json       # LoRA configuration
│   └── tokenizer files
├── convert_to_hf_dataset.py      # Dataset conversion script
├── peft_training_script.py       # PEFT training script
└── requirements.txt              # Dependencies
```

## Supported Document Types

The script automatically processes various document types:
- Employment contracts
- Policy documents
- Working agreements
- Leave policies
- Salary review letters

## Training Approach

The fine-tuning uses causal language modeling (CLM) which:
1. **Continuous Text Learning**: Model learns to predict next tokens in document sequences
2. **Document Context**: Each chunk includes document header for context
3. **Overlapping Chunks**: Maintains context across document boundaries
4. **Efficient Training**: LoRA adapts only key attention layers

## Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended for training)
- 8GB+ RAM (for model loading)

## Notes

- The script uses `microsoft/DialoGPT-medium` as the default base model
- LoRA is applied to attention and projection layers
- Training uses mixed precision (FP16) for efficiency
- The dataset is automatically split into train/validation sets
