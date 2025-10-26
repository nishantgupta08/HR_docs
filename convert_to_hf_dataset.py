#!/usr/bin/env python3
"""
Document to Hugging Face Dataset Conversion for PEFT Fine-tuning
Converts Word documents to a format suitable for causal language modeling with Mistral.
"""

import os
import json
import re
from pathlib import Path
from typing import List, Dict, Any
from docx import Document
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
import pandas as pd
from sklearn.model_selection import train_test_split

class DocumentProcessor:
    """Processes Word documents and converts them to training format."""
    
    def __init__(self, data_dir: str = "data", tokenizer_name: str = "mistralai/Mistral-7B-v0.1"):
        self.data_dir = Path(data_dir)
        self.tokenizer_name = tokenizer_name
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        # Add padding token if it doesn't exist
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def extract_text_from_docx(self, file_path: Path) -> str:
        """Extract text content from a Word document."""
        try:
            doc = Document(file_path)
            text = []
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text.append(paragraph.text.strip())
            
            return "\n".join(text)
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return ""
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text content."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s.,!?;:()-]', '', text)
        return text.strip()
    
    def create_training_examples(self, text: str, filename: str) -> List[Dict[str, str]]:
        """Create training examples for causal language modeling."""
        examples = []
        
        # For CLM, we want continuous text sequences
        # Split the document into overlapping chunks for training
        chunk_size = 1024  # Adjust based on your model's max length
        overlap = 256  # Overlap between chunks to maintain context
        
        # Clean and prepare the text
        cleaned_text = self.clean_text(text)
        
        # Add document header for context
        document_header = f"Document: {filename}\n\n"
        full_text = document_header + cleaned_text
        
        # Split into overlapping chunks
        start = 0
        while start < len(full_text):
            end = start + chunk_size
            chunk = full_text[start:end]
            
            # Only include chunks that are substantial
            if len(chunk.strip()) > 100:
                examples.append({
                    "text": chunk.strip()
                })
            
            # Move start position with overlap
            start = end - overlap
            
            # Break if we've covered the entire text
            if start >= len(full_text):
                break
        
        return examples
    
    
    def process_all_documents(self) -> List[Dict[str, str]]:
        """Process all documents in the data directory."""
        all_examples = []
        
        docx_files = list(self.data_dir.glob("*.docx"))
        print(f"Found {len(docx_files)} documents to process")
        
        for file_path in docx_files:
            print(f"Processing: {file_path.name}")
            text = self.extract_text_from_docx(file_path)
            
            if text:
                text = self.clean_text(text)
                examples = self.create_training_examples(text, file_path.name)
                all_examples.extend(examples)
                print(f"  Created {len(examples)} training examples")
            else:
                print(f"  No text extracted from {file_path.name}")
        
        return all_examples
    
    def create_dataset(self, examples: List[Dict[str, str]]) -> DatasetDict:
        """Create Hugging Face dataset from examples for CLM."""
        if not examples:
            raise ValueError("No examples to create dataset from")
        
        # For CLM, we just need the text field
        # Convert to DataFrame for easier manipulation
        df = pd.DataFrame(examples)
        
        # Split into train and validation
        train_df, val_df = train_test_split(df, test_size=0.1, random_state=42)
        
        # Create datasets
        train_dataset = Dataset.from_pandas(train_df)
        val_dataset = Dataset.from_pandas(val_df)
        
        dataset_dict = DatasetDict({
            'train': train_dataset,
            'validation': val_dataset
        })
        
        return dataset_dict
    
    def save_dataset(self, dataset: DatasetDict, output_dir: str = "hf_dataset"):
        """Save the dataset to disk."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save the dataset
        dataset.save_to_disk(str(output_path))
        
        # Save metadata
        metadata = {
            "total_examples": len(dataset['train']) + len(dataset['validation']),
            "train_examples": len(dataset['train']),
            "validation_examples": len(dataset['validation']),
            "tokenizer": self.tokenizer_name,
            "created_from": str(self.data_dir)
        }
        
        with open(output_path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Dataset saved to {output_path}")
        print(f"Total examples: {metadata['total_examples']}")
        print(f"Train examples: {metadata['train_examples']}")
        print(f"Validation examples: {metadata['validation_examples']}")

def main():
    """Main function to process documents and create dataset."""
    processor = DocumentProcessor()
    
    print("Processing documents...")
    examples = processor.process_all_documents()
    
    if not examples:
        print("No examples created. Check your documents.")
        return
    
    print(f"Created {len(examples)} total examples")
    
    print("Creating dataset...")
    dataset = processor.create_dataset(examples)
    
    print("Saving dataset...")
    processor.save_dataset(dataset)
    
    print("Dataset creation completed!")

if __name__ == "__main__":
    main()
