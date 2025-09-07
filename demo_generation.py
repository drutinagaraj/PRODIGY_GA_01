"""
Demo script for GPT-2 Custom Text Generator
This script demonstrates how to use the trained model for text generation.
"""

import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel
import os

def load_model_and_tokenizer(model_path="./gpt2-custom-model"):
    """Load the trained model and tokenizer"""
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}")
        print("Please run gpt2_custom_generator.py first to train the model.")
        return None, None
    
    print(f"Loading model from {model_path}...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_path)
    model = GPT2LMHeadModel.from_pretrained(model_path)

    # Ensure pad token is set for generation compatibility
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    print("Model loaded successfully!")
    return model, tokenizer

def generate_text_demo(model, tokenizer, prompt, max_length=100):
    """Generate text from a prompt"""
    if model is None or tokenizer is None:
        print("Model not loaded!")
        return
    
    device = next(model.parameters()).device
    
    # Encode the input prompt
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {key: tensor.to(device) for key, tensor in inputs.items()}
    
    # Generate text
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=0.9,
            pad_token_id=tokenizer.eos_token_id,
            num_return_sequences=1
        )
    
    # Decode the generated text
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return generated_text

def main():
    """Demo with example prompts"""
    print("GPT-2 Custom Text Generator - Demo")
    print("="*50)
    
    # Load model
    model, tokenizer = load_model_and_tokenizer()
    
    if model is None:
        return
    
    # Example prompts
    example_prompts = [
        "Hello I am huzaif deshmukh",
        "Currently working with",
        "We are working on",
        "This project involves",
        "The future of AI is",
        "Machine learning can",
        "Transformers are",
        "Fine-tuning helps"
    ]
    
    print("\nGenerating text for example prompts:")
    print("-" * 50)
    
    for i, prompt in enumerate(example_prompts, 1):
        print(f"\n{i}. Prompt: '{prompt}'")
        generated_text = generate_text_demo(model, tokenizer, prompt)
        print(f"   Generated: {generated_text}")
        print("-" * 50)
    
    # Interactive mode
    print("\nInteractive Mode - Enter your own prompts!")
    print("Type 'quit' to exit")
    print("-" * 50)
    
    while True:
        try:
            user_prompt = input("\nEnter your prompt: ").strip()
            
            if user_prompt.lower() == 'quit':
                print("Goodbye!")
                break
            
            if not user_prompt:
                print("Please enter a prompt!")
                continue
            
            generated_text = generate_text_demo(model, tokenizer, user_prompt)
            print(f"\nGenerated Text:\n{generated_text}")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main() 