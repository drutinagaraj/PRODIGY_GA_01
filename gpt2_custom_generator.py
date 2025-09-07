"""
Project: GPT-2 Based Custom Text Generator
🔧 Objective: Fine-tune GPT-2 on a custom dataset to generate contextually relevant and stylistically consistent text from any given user prompt.

📝 Description:
This project trains a GPT-2 model using Hugging Face Transformers on your own dataset (data.txt). After training, the model can be used to generate realistic and stylistic text continuations based on any user input prompt.

🎯 Features:
- Fine-tunes GPT-2 on your dataset
- Saves the trained model and tokenizer
- Accepts user input prompts and generates coherent text
- Interactive text generation interface

📁 Required Files:
- data.txt (your training text file)

⚙ Steps:
1. Load GPT-2 model and tokenizer
2. Load and tokenize your custom dataset
3. Fine-tune GPT-2 using Hugging Face Trainery
4. Save model for reuse
5. Create a function to prompt the model for text generation
"""

import os
import torch
from transformers import (
    GPT2Tokenizer, 
    GPT2LMHeadModel, 
    TextDataset, 
    DataCollatorForLanguageModeling, 
    Trainer, 
    TrainingArguments
)
import warnings
warnings.filterwarnings('ignore')

class GPT2CustomGenerator:
    def __init__(self, model_name="gpt2", dataset_path="data.txt"):
        self.model_name = model_name
        self.dataset_path = dataset_path
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🚀 Using device: {self.device}")
        
    def setup_model_and_tokenizer(self):
        """Step 1: Load GPT-2 tokenizer and model"""
        print("📥 Loading GPT-2 tokenizer and model...")
        self.tokenizer = GPT2Tokenizer.from_pretrained(self.model_name)
        self.model = GPT2LMHeadModel.from_pretrained(self.model_name)
        
        # Add padding token to avoid warnings
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.model.to(self.device)
        print("✅ Model and tokenizer loaded successfully!")
        
    def prepare_dataset(self, block_size=128):
        """Step 2: Prepare dataset"""
        print(f"📊 Loading dataset from {self.dataset_path}...")
        
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Dataset file {self.dataset_path} not found!")
            
        train_dataset = TextDataset(
            tokenizer=self.tokenizer,
            file_path=self.dataset_path,
            block_size=block_size
        )
        
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer, 
            mlm=False
        )
        
        print(f"✅ Dataset prepared with {len(train_dataset)} examples")
        return train_dataset, data_collator
        
    def train_model(self, train_dataset, data_collator, output_dir="./gpt2-custom-model"):
        """Step 3 & 4: Train the model"""
        print("🎯 Setting up training arguments...")
        
        training_args = TrainingArguments(
            output_dir=output_dir,
            overwrite_output_dir=True,
            num_train_epochs=3,
            per_device_train_batch_size=2,
            save_steps=500,
            save_total_limit=2,
            prediction_loss_only=True,
            logging_steps=100,
            learning_rate=5e-5,
            warmup_steps=100,
            weight_decay=0.01,
            gradient_accumulation_steps=4,
        )
        
        print("🤖 Setting up trainer...")
        trainer = Trainer(
            model=self.model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=train_dataset,
        )
        
        print("🔥 Starting training...")
        trainer.train()
        
        print("💾 Saving model and tokenizer...")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print(f"✅ Model saved to {output_dir}")
        
        return output_dir
        
    def load_trained_model(self, model_path="./gpt2-custom-model"):
        """Load the trained model for inference"""
        print(f"📥 Loading trained model from {model_path}...")
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_path)
        self.model = GPT2LMHeadModel.from_pretrained(model_path)
        self.model.to(self.device)
        print("✅ Trained model loaded successfully!")
        
    def generate_text(self, prompt, max_length=100, temperature=0.9, top_k=50, top_p=0.95):
        """Step 7: Function to generate text from prompt"""
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not loaded! Please call load_trained_model() first.")
            
        print(f"🎯 Generating text for prompt: '{prompt}'")
        
        # Encode the input prompt
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # Generate text
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                do_sample=True,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                pad_token_id=self.tokenizer.eos_token_id,
                num_return_sequences=1
            )
        
        # Decode the generated text
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return generated_text
        
    def interactive_generation(self):
        """Interactive text generation interface"""
        print("\n" + "="*60)
        print("🎭 GPT-2 Custom Text Generator - Interactive Mode")
        print("="*60)
        print("Type 'quit' to exit")
        print("Type 'settings' to adjust generation parameters")
        print("-"*60)
        
        # Default generation parameters
        params = {
            'max_length': 100,
            'temperature': 0.9,
            'top_k': 50,
            'top_p': 0.95
        }
        
        while True:
            try:
                prompt = input("\n🎯 Enter your prompt: ").strip()
                
                if prompt.lower() == 'quit':
                    print("👋 Goodbye!")
                    break
                    
                elif prompt.lower() == 'settings':
                    print("\n⚙️ Current settings:")
                    for key, value in params.items():
                        print(f"  {key}: {value}")
                    
                    print("\nEnter new values (press Enter to keep current):")
                    for key in params:
                        new_value = input(f"  {key} ({params[key]}): ").strip()
                        if new_value:
                            try:
                                params[key] = float(new_value) if key != 'max_length' else int(new_value)
                            except ValueError:
                                print(f"⚠️ Invalid value for {key}, keeping current value")
                    continue
                
                elif not prompt:
                    print("⚠️ Please enter a prompt!")
                    continue
                
                # Generate text
                generated_text = self.generate_text(
                    prompt, 
                    max_length=params['max_length'],
                    temperature=params['temperature'],
                    top_k=params['top_k'],
                    top_p=params['top_p']
                )
                
                print(f"\n🧠 Generated Text:\n{generated_text}")
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")

def main():
    """Main function to run the complete pipeline"""
    print("🚀 GPT-2 Custom Text Generator")
    print("="*50)
    
    # Initialize the generator
    generator = GPT2CustomGenerator()
    
    # Check if trained model exists
    model_path = "./gpt2-custom-model"
    
    if os.path.exists(model_path):
        print("📁 Found existing trained model!")
        choice = input("Do you want to use the existing model? (y/n): ").lower()
        
        if choice == 'y':
            generator.load_trained_model(model_path)
            generator.interactive_generation()
            return
    
    # Train new model
    print("🆕 Training new model...")
    
    # Step 1: Setup model and tokenizer
    generator.setup_model_and_tokenizer()
    
    # Step 2: Prepare dataset
    train_dataset, data_collator = generator.prepare_dataset()
    
    # Step 3 & 4: Train the model
    output_dir = generator.train_model(train_dataset, data_collator)
    
    # Step 5: Load the trained model
    generator.load_trained_model(output_dir)
    
    # Step 6: Interactive generation
    generator.interactive_generation()

if __name__ == "__main__":
    main() 