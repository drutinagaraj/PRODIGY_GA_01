# GPT-2 Custom Text Generator

🔧 **Objective**: Fine-tune GPT-2 on a custom dataset to generate contextually relevant and stylistically consistent text from any given user prompt.

## 📝 Description

This project trains a GPT-2 model using Hugging Face Transformers on your own dataset (`data.txt`). After training, the model can be used to generate realistic and stylistic text continuations based on any user input prompt.

## 🎯 Features

- ✅ Fine-tunes GPT-2 on your custom dataset
- ✅ Saves the trained model and tokenizer for reuse
- ✅ Accepts user input prompts and generates coherent text
- ✅ Interactive text generation interface
- ✅ Adjustable generation parameters (temperature, top-k, top-p)
- ✅ Demo script with example prompts
- ✅ Automatic device detection (CPU/GPU)

## 📁 Project Structure

```
├── gpt2_custom_generator.py    # Main training and generation script
├── demo_generation.py          # Demo script for testing
├── data.txt                   # Your training dataset
├── requirements.txt           # Python dependencies
├── README.md                 # This file
└── Prodigy_task01.py        # Original exploration script
```

## 🚀 Installation

1. **Install Python dependencies**:
   ```bash
   uv add -r requirements.txt
   ```

2. **Verify your dataset**:
   - Ensure `data.txt` exists in the project directory
   - The file should contain your training text

## 🎮 Usage

### Option 1: Complete Training and Generation

Run the main script to train a new model and start interactive generation:

```bash
python gpt2_custom_generator.py
```

This will:
1. Load GPT-2 model and tokenizer
2. Prepare your dataset from `data.txt`
3. Fine-tune the model for 3 epochs
4. Save the trained model to `./gpt2-custom-model/`
5. Start interactive text generation

### Option 2: Demo with Pre-trained Model

If you already have a trained model, use the demo script:

```bash
python demo_generation.py
```

This will:
1. Load your existing trained model
2. Show example generations
3. Start interactive mode

## 🎭 Interactive Commands

When in interactive mode, you can:

- **Enter any prompt** to generate text
- **Type `settings`** to adjust generation parameters:
  - `max_length`: Maximum length of generated text
  - `temperature`: Controls randomness (0.1-2.0)
  - `top_k`: Number of top tokens to consider
  - `top_p`: Nucleus sampling parameter
- **Type `quit`** to exit

## ⚙️ Generation Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_length` | 100 | Maximum length of generated text |
| `temperature` | 0.9 | Controls randomness (higher = more random) |
| `top_k` | 50 | Number of top tokens to consider |
| `top_p` | 0.95 | Nucleus sampling parameter |

## 🔧 Training Configuration

The model is trained with the following settings:
- **Epochs**: 3
- **Batch size**: 2
- **Learning rate**: 5e-5
- **Block size**: 128 tokens
- **Save steps**: 500
- **Gradient accumulation**: 4 steps

## 📊 Dataset Format

Your `data.txt` file should contain:
- Plain text content
- One sentence per line (recommended)
- Sufficient data for meaningful training (at least a few hundred lines)

Example:
```
Hello I am Huzaif Deshmukh.
First year engineering student specializing in Artificial Intelligence and Data Science.
Currently working with Prodigy Infotech as a Generative AI intern.
```

## 🎯 Example Usage

### Training and Generation
```python
from gpt2_custom_generator import GPT2CustomGenerator

# Initialize generator
generator = GPT2CustomGenerator()

# Setup and train
generator.setup_model_and_tokenizer()
train_dataset, data_collator = generator.prepare_dataset()
output_dir = generator.train_model(train_dataset, data_collator)

# Load trained model and generate
generator.load_trained_model(output_dir)
text = generator.generate_text("The future of AI is")
print(text)
```

### Direct Generation
```python
# Load existing model
generator = GPT2CustomGenerator()
generator.load_trained_model("./gpt2-custom-model")

# Generate text
text = generator.generate_text("Machine learning can", max_length=150)
print(text)
```

## 🚨 Troubleshooting

### Common Issues:

1. **CUDA out of memory**: Reduce batch size in training arguments
2. **Model not found**: Ensure you've trained the model first
3. **Dataset not found**: Check that `data.txt` exists in the project directory
4. **Poor generation quality**: 
   - Increase training epochs
   - Add more diverse training data
   - Adjust generation parameters

### Performance Tips:

- Use GPU if available for faster training
- Increase `block_size` for longer context
- Adjust `learning_rate` for better convergence
- Use more training data for better results

## 📈 Expected Output

After training, the model should generate text that:
- Maintains the style and tone of your training data
- Produces coherent and contextually relevant continuations
- Shows understanding of the domain-specific vocabulary

## 🔄 Model Persistence

The trained model is saved to `./gpt2-custom-model/` and includes:
- Model weights (`pytorch_model.bin`)
- Tokenizer files (`tokenizer.json`, `vocab.json`)
- Configuration files (`config.json`)

## 📝 License

This project is for educational purposes as part of the Prodigy InfoTech internship program.

---

**Happy Text Generation! 🚀** 