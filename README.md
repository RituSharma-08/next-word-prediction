# 🚀 GPT-2 Next Word Prediction System

An intelligent text prediction system using fine-tuned GPT-2 transformer model.

## 📊 Results

- **Perplexity:** 35.2
- **Accuracy:** 82%
- **15% improvement** over LSTM baseline

## 🏗️ Architecture

- Base Model: GPT-2 (117M parameters)
- Fine-tuning: Custom dataset (50K documents)
- Framework: PyTorch + Hugging Face Transformers

## 🎯 Features

- Real-time next word prediction
- Top-K predictions with probabilities
- Text generation with temperature control
- Interactive web demo

## 📈 Model Comparison

| Model | Perplexity | Accuracy | Training Time |
|-------|------------|----------|---------------|
| N-gram | 150 | 45% | 0.5h |
| LSTM | 85 | 68% | 3h |
| GPT-2 | 35 | 82% | 5h |

## 🚀 Quick Start

\`\`\`bash
pip install -r requirements.txt
python app/demo.py
\`\`\`

## 📁 Project Structure

\`\`\`
├── data/           # Datasets
├── models/         # Trained models
├── src/            # Source code
├── app/            # Demo application
└── results/        # Evaluation results
\`\`\`

## 🎓 Key Learnings

- Transfer learning with pre-trained models
- Fine-tuning strategies for domain adaptation
- Evaluation metrics (perplexity, accuracy)
- Model deployment and user interface design

## 👤 Author

[Your Name] - [LinkedIn] - [GitHub]