#!/usr/bin/env python3
"""
Inference Script for Fine-tuned Mistral Model
Loads and runs inference on the PEFT fine-tuned Mistral model.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig
from pathlib import Path
from typing import List, Dict, Any, Optional
import json
from config import InferenceConfig, get_config

class MistralInference:
    """Inference class for the fine-tuned Mistral model."""
    
    def __init__(self, model_path: str = "peft_model", config: Optional[InferenceConfig] = None):
        self.model_path = Path(model_path)
        self.config = config or InferenceConfig()
        self.tokenizer = None
        self.model = None
        self.peft_model = None
        
    def load_model(self):
        """Load the fine-tuned model and tokenizer."""
        print(f"Loading model from: {self.model_path}")
        
        # Check if model exists
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}. Train the model first.")
        
        # Load tokenizer
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        
        # Add padding token if it doesn't exist
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Load base model
        print("Loading base model...")
        self.model = AutoModelForCausalLM.from_pretrained(
            "mistralai/Mistral-7B-v0.1",
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        # Load PEFT model
        print("Loading PEFT adapter...")
        self.peft_model = PeftModel.from_pretrained(self.model, self.model_path)
        
        # Set to evaluation mode
        self.peft_model.eval()
        
        print("Model loaded successfully!")
    
    def generate_response(self, prompt: str, **kwargs) -> str:
        """Generate a response for the given prompt."""
        if self.peft_model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Tokenize input
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.peft_model.device)
        
        # Generation parameters
        generation_config = {
            "max_new_tokens": kwargs.get("max_new_tokens", self.config.max_new_tokens),
            "temperature": kwargs.get("temperature", self.config.temperature),
            "top_p": kwargs.get("top_p", self.config.top_p),
            "top_k": kwargs.get("top_k", self.config.top_k),
            "repetition_penalty": kwargs.get("repetition_penalty", self.config.repetition_penalty),
            "do_sample": kwargs.get("do_sample", self.config.do_sample),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        
        # Generate response
        with torch.no_grad():
            outputs = self.peft_model.generate(
                **inputs,
                **generation_config
            )
        
        # Decode response
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove the input prompt from the response
        if response.startswith(prompt):
            response = response[len(prompt):].strip()
        
        return response
    
    def chat(self, message: str, **kwargs) -> str:
        """Chat interface with the model."""
        # Format the message as an instruction
        formatted_prompt = f"### Instruction:\n{message}\n\n### Response:\n"
        
        return self.generate_response(formatted_prompt, **kwargs)
    
    def summarize_document(self, text: str, **kwargs) -> str:
        """Summarize a document."""
        prompt = f"### Instruction:\nSummarize the following document:\n\n### Input:\n{text}\n\n### Response:\n"
        return self.generate_response(prompt, **kwargs)
    
    def answer_question(self, question: str, context: str = "", **kwargs) -> str:
        """Answer a question, optionally with context."""
        if context:
            prompt = f"### Instruction:\nAnswer the following question based on the provided context:\n\n### Input:\nQuestion: {question}\nContext: {context}\n\n### Response:\n"
        else:
            prompt = f"### Instruction:\nAnswer the following question:\n\n### Input:\n{question}\n\n### Response:\n"
        
        return self.generate_response(prompt, **kwargs)
    
    def explain_concept(self, concept: str, **kwargs) -> str:
        """Explain a concept."""
        prompt = f"### Instruction:\nExplain the following concept:\n\n### Input:\n{concept}\n\n### Response:\n"
        return self.generate_response(prompt, **kwargs)
    
    def batch_inference(self, prompts: List[str], **kwargs) -> List[str]:
        """Run inference on multiple prompts."""
        responses = []
        for prompt in prompts:
            response = self.generate_response(prompt, **kwargs)
            responses.append(response)
        return responses

def interactive_chat():
    """Interactive chat interface."""
    print("Loading Mistral PEFT model...")
    inference = MistralInference()
    inference.load_model()
    
    print("\n" + "="*50)
    print("Mistral PEFT Chat Interface")
    print("Type 'quit' to exit, 'help' for commands")
    print("="*50)
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            elif user_input.lower() == 'help':
                print_help()
                continue
            elif not user_input:
                continue
            
            print("Mistral: ", end="", flush=True)
            response = inference.chat(user_input)
            print(response)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")

def print_help():
    """Print help information."""
    print("""
Available commands:
- Ask any question about HR policies, employment contracts, etc.
- Type 'summarize: <text>' to summarize text
- Type 'explain: <concept>' to explain a concept
- Type 'quit' to exit
- Type 'help' to show this message
""")

def demo_inference():
    """Demonstrate the model's capabilities."""
    print("Loading Mistral PEFT model...")
    inference = MistralInference()
    inference.load_model()
    
    print("\n" + "="*50)
    print("Mistral PEFT Demo")
    print("="*50)
    
    # Demo questions
    demo_questions = [
        "What are the key points of an employment contract?",
        "Explain the maternity leave policy.",
        "What is the difference between fixed-term and permanent employment?",
        "How does the home working policy work?",
        "What are the main responsibilities of an employee?"
    ]
    
    for i, question in enumerate(demo_questions, 1):
        print(f"\nDemo {i}: {question}")
        print("-" * 50)
        response = inference.chat(question)
        print(f"Response: {response}")
        print()

def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Mistral PEFT Inference")
    parser.add_argument("--mode", choices=["interactive", "demo"], default="interactive",
                       help="Mode to run: interactive chat or demo")
    parser.add_argument("--model_path", default="peft_model",
                       help="Path to the fine-tuned model")
    parser.add_argument("--question", type=str,
                       help="Single question to ask (non-interactive mode)")
    parser.add_argument("--max_tokens", type=int, default=512,
                       help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7,
                       help="Sampling temperature")
    
    args = parser.parse_args()
    
    if args.question:
        # Single question mode
        inference = MistralInference(model_path=args.model_path)
        inference.load_model()
        response = inference.chat(
            args.question,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature
        )
        print(f"Question: {args.question}")
        print(f"Response: {response}")
    elif args.mode == "demo":
        demo_inference()
    else:
        interactive_chat()

if __name__ == "__main__":
    main()
