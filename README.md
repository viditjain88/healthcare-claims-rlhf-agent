# Healthcare Claim Adjudication Reinforcement Fine-Tuning Agent

This project implements an AI agentic system using [CrewAI](https://crewai.com) and [Ollama](https://ollama.com) (specifically the Gemma model) to perform healthcare claim adjudication.

## Core Concept

The system is designed to simulate a "Reinforcement Learning from Human/AI Feedback" (RLHF/RLAIF) loop. 

1.  **Adjudicator Agent**: Analyses a medical claim and decides whether to approve or deny it based on policy.
2.  **QA/Evaluator Agent**: Reviews the decision against a set of "Gold Standard" business rules and assigns a score and feedback.
3.  **Data Collection**: The system logs the Input (Claim), Output (Decision), and Reward (Score/Feedback) into a dataset (`fine_tuning_dataset.jsonl`).
4.  **Fine-Tuning**: A training script (`train.py`) uses the collected high-quality examples to fine-tune the Gemma model via LoRA (Low-Rank Adaptation), closing the learning loop.

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running.
- Pull the Gemma model: `ollama pull gemma` (or `gemma:2b`).
- For training: A GPU is highly recommended.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Generate Training Data (The Agentic Loop)

Run the main script to process sample claims and generate training data:

```bash
python main.py
```
This will create `fine_tuning_dataset.jsonl`.

### 2. Fine-Tune the Model

Once data is collected, run the training script:

```bash
python train.py
```
This script uses the Hugging Face `transformers` and `trl` libraries to fine-tune the `google/gemma-2b` model using the generated dataset.

## File Structure

- `agents.py`: Defines the CrewAI agents.
- `tasks.py`: Defines the specific tasks for adjudication and evaluation.
- `main.py`: Orchestrates the process and saves the fine-tuning dataset.
- `train.py`: A script to fine-tune the model using the collected data.
