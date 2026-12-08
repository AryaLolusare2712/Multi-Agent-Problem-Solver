## License

This project is licensed under the [MIT License](LICENSE).

# Multi-Agent Problem Solver

## Project contribution

Illustrates how specialised AI roles can divide research, reasoning, strategy, and critique before producing a consolidated answer.

## Architecture

```mermaid
flowchart LR
  U[Problem] --> A[CEO]
  A --> B[Research]
  B --> C[Coder]
  C --> D[Critic]
  D --> S[Final synthesis]
  S --> R[Critic review]
  R -->|Changes needed| V[Revision]
  V --> R
  R -->|Accepted or review limit| O[Final answer]
```

A Generative AI-powered multi-agent system that collaboratively solves complex problems using **4 specialized agents** powered by **Google Gemini 3.5 Flash Lite**.

[![Live demo](https://img.shields.io/badge/Live%20demo-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/spaces/Arya0912/Multi-Agent_Problem_Solver)

## Screenshots

![Multi-Agent Problem Solver](docs/screenshots/multi-agent-solver.png)

## How It Works

The system pipelines your problem through 4 specialized agents in sequence:

| Agent | Role | Responsibility |
|-------|------|---------------|
| **CEO Agent** | Strategic Planner | Breaks the problem into a high-level plan with clear action items |
| **Research Agent** | Information Analyst | Gathers relevant knowledge, identifies trade-offs and edge cases |
| **Coder Agent** | Technical Implementer | Produces concrete solutions, code, algorithms, or procedures |
| **Critic Agent** | Quality Reviewer | Reviews all outputs, identifies gaps, and synthesizes improvements |

The final answer is reviewed by the critic. When changes are requested, the answer is revised and reviewed again until the critic gives a positive or neutral verdict. To avoid endless API calls, the process stops after four reviews and clearly flags the answer if changes are still needed. Each review appears in the Critic tab.

After the agents finish, a synthesis pass combines their outputs before the final review. The research agent uses the language model's knowledge; it does not perform a live web search.

## Tech Stack

- **Python** — Core backend
- **Gradio** — Interactive web UI
- **Google Gemini 3.5 Flash Lite** — LLM powering all agents
- **NetworkX + Matplotlib** — Agent collaboration graph visualization
- **Hugging Face Spaces** — Deployment platform

## Usage

1. Enter your [Google Gemini API Key](https://aistudio.google.com/app/apikey)
2. Type your problem in the text box
3. Click **⚡ SOLVE**
4. Watch agents work in real-time across the tabs
5. Read the final synthesized answer at the bottom

## Run locally

Clone the repository, create a Python virtual environment, install dependencies, and start the app:

```bash
git clone https://github.com/AryaLolusare2712/Multi-Agent-Problem-Solver.git
cd Multi-Agent-Problem-Solver
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run:

```bash
pip install -r requirements.txt
python app.py
```

Open the local URL printed by Gradio and enter a Gemini API key in the app.

## Example Problems

- *"Design a scalable microservices architecture for a real-time chat app"*
- *"How do I implement a recommendation engine with limited user data?"*
- *"Explain the trade-offs between SQL and NoSQL for an e-commerce platform"*
- *"Write a Python script to scrape and analyze stock prices"*
- *"How can a small startup compete with large tech companies in AI?"*

## API Key

Get your free Gemini API key at [Google AI Studio](https://aistudio.google.com/app/apikey).  
The demo sends your key to the Hugging Face Space to make requests to Google's Gemini API. Requests may be subject to your account's quota and pricing.
