"""
Test script to verify the GPT-2 Custom Text Generator setup
"""

import sys
import os

def test_imports():
    """Test if all required packages can be imported"""
    print("🔍 Testing imports...")
    
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        print(f"✅ CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"✅ CUDA device: {torch.cuda.get_device_name()}")
    except ImportError as e:
        print(f"❌ PyTorch import failed: {e}")
        return False
    
    try:
        from transformers import GPT2Tokenizer, GPT2LMHeadModel
        print("✅ Transformers imported successfully")
    except ImportError as e:
        print(f"❌ Transformers import failed: {e}")
        return False
    
    try:
        from transformers import TextDataset, DataCollatorForLanguageModeling, Trainer, TrainingArguments
        print("✅ All required transformers modules imported")
    except ImportError as e:
        print(f"❌ Transformers modules import failed: {e}")
        return False
    
    return True

def test_dataset():
    """Test if the dataset file exists"""
    print("\n📊 Testing dataset...")
    
    if os.path.exists("data.txt"):
        with open("data.txt", "r", encoding="utf-8") as f:
            lines = f.readlines()
        print(f"✅ Dataset found: {len(lines)} lines")
        print(f"✅ Dataset size: {os.path.getsize('data.txt')} bytes")
        return True
    else:
        print("❌ Dataset file 'data.txt' not found!")
        return False

def test_model_loading():
    """Test if GPT-2 model can be loaded"""
    print("\n🤖 Testing model loading...")
    
    try:
        from transformers import GPT2Tokenizer, GPT2LMHeadModel
        import torch
        
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        model = GPT2LMHeadModel.from_pretrained("gpt2")
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        
        print("✅ GPT-2 model loaded successfully")
        print(f"✅ Model device: {device}")
        return True
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False

def test_generation():
    """Test basic text generation"""
    print("\n🎯 Testing text generation...")
    
    try:
        from transformers import GPT2Tokenizer, GPT2LMHeadModel
        import torch
        
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        model = GPT2LMHeadModel.from_pretrained("gpt2")
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        
        # Test generation
        prompt = "Hello I am"
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=50,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                temperature=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("✅ Text generation successful")
        print(f"✅ Generated: {generated_text}")
        return True
    except Exception as e:
        print(f"❌ Text generation failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 GPT-2 Custom Text Generator - Setup Test")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Dataset Test", test_dataset),
        ("Model Loading Test", test_model_loading),
        ("Generation Test", test_generation)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        if test_func():
            passed += 1
        else:
            print(f"❌ {test_name} failed!")
    
    print(f"\n{'='*50}")
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Your setup is ready.")
        print("\nNext steps:")
        print("1. Run: python gpt2_custom_generator.py")
        print("2. Or run: python demo_generation.py (if model exists)")
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
        print("\nTroubleshooting:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Ensure data.txt exists in the project directory")
        print("3. Check your Python environment")

if __name__ == "__main__":
    main() 