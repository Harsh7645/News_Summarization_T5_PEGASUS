# T5 vs PEGASUS: Abstractive News Summarization

Suvidha Foundation ML Internship Project comparing T5 and PEGASUS models for news summarization.

## 🎯 Project Overview

Fine-tuned and evaluated two state-of-the-art transformer models for abstractive summarization:
- **T5-small** (Text-to-Text Transfer Transformer)
- **PEGASUS** (Pre-training with Extracted Gap-sentences)

## 📊 Results

### CNN/DailyMail Dataset (50 samples)
| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|-------|---------|---------|---------|
| T5 | 33.26 | 15.04 | 24.55 |
| PEGASUS | **38.87** | **18.74** | **30.32** |

### Synthetic Indian News Dataset (100 samples)
| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|-------|---------|---------|---------|
| T5 | **38.73** | **19.12** | **29.39** |
| PEGASUS | 36.16 | 17.69 | 27.26 |

## 🚀 Quick Start

