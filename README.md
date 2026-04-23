<div align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue?logo=python" alt="Python Version" />
  <img src="https://img.shields.io/badge/Framework-LangGraph-orange" alt="LangGraph" />
  <img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi" alt="FastAPI" />
  <img src="https://img.shields.io/badge/RAG-FAISS-green" alt="FAISS" />
  
  <h1>🎬 AutoStream — Agentic Social-to-Lead Workflow</h1>
  <p>An intelligent, state-driven Conversational Generative AI agent that converts social media conversations into qualified business leads for AutoStream (an AI-powered video editing SaaS platform).</p>
</div>

---

## 🚀 Overview

AutoStream is far beyond a simple chatbot. It is a full **State-Driven Workflow Agent** built using **LangGraph** designed specifically for real-world sales operations. Built as part of an Advanced AI engineering challenge, the agent handles multi-turn conversations, retrieves dynamic pricing and plan knowledge using local RAG, identifies user intent automatically, and navigates high-intent users through a seamless, robust lead generation funnel.

### 🌟 High-Level Features
- 🧠 **Dynamic Intent Classification**: Evaluates every user turn to route them seamlessly between Greeting, Product Inquiry, and High-Intent lead funneling.
- 📚 **Locally Embedded RAG Pipeline**: Hardcoded answers are completely removed. System runs a Local FAISS vector index using `sentence-transformers` for instant, zero-cost knowledge retrieval.
- 🎯 **Stateful Lead Extraction**: Uses dynamic routing to track metrics across 5+ message turns. Automatically extracts identifying info (Name, Email, Creator Platform) without ever re-asking for established data.
- 💻 **Modern SaaS Web UI**: Integrated with a robust FastAPI backend. The frontend is built on vanilla HTML/JS/CSS utilizing cutting-edge aesthetics (Glassmorphism, animated backgrounds, live tracking sidebars).
- 🛡️ **Fail-safe Engine**: Automatically recovers from API timeouts with a highly-conversational Fallback Mock Engine to ensure zero-downtime experiences.

---

## 📂 Architecture & Stack

### Core Technologies
- **LangChain & LangGraph**: Manages workflow states, branching dialogue logic, memory, and LLM orchestration.
- **FastAPI / Uvicorn**: A lightning-fast ASGI Python server executing async HTTP routes bridging the React-style frontend with the Agent.
- **FAISS & Sentence-Transformers**: Provides lightning-fast similarity search without needing expensive external Embeddings APIs.

### The LangGraph Workflow
The system uses a cyclic, directed graph model rather than simple sequential chains:

```mermaid
graph TD
    User([User Message]) --> Classify[Intention Classifier Node]
    Classify -- Routing --> Greet[Greeting Node]
    Classify -- Routing --> RAG[RAG Discovery Node]
    Classify -- Routing --> Lead[Lead Capture Node]
    
    Lead --> Extract[Information Extraction Node]
    Extract --> Check{Complete Profile?}
    
    Check -- No --> Output([Wait for next User Message])
    Check -- Yes --> Tool[Execute System Hook: mock_lead_capture]
    Tool --> Finish([End Cycle / Lead Complete])
```

---

## 🖥️ Local Usage & Installation

### 1. Prerequisites
- Python 3.9+ installed and accessible via PATH.
- (Optional) A `HuggingFace / Google Gemini` access token placed inside a local `.env` file. If none is supplied, the Offline Conversational Fallback Engine takes over seamlessly.

### 2. Quick Setup

```bash
# Clone the repository
git clone https://github.com/your-username/autostream-ai-agent.git
cd autostream-ai-agent

# Install core dependencies safely
pip install -r requirements.txt
```

### 3. Launching the Web Application

The system ships with a highly aesthetic web dashboard wrapper out of the box.

```bash
# Run the FastAPI production-wrapped launch script
python start_server.py
```
> **Note**: The first initialization may take ~10-15 seconds to cache local transformer weights into memory. 

Once the terminal outputs `Uvicorn running on http://127.0.0.1:8000`, open your web browser and navigate to:
**[http://localhost:8000](http://localhost:8000)**

---

## 🤖 Feature Deep-Dive

### Smart Intent Detection 
Instead of matching basic regex terms, the Agent passes a window of previous conversation states to a primary classifier that labels the request as `#GREETING`, `#INQUIRY`, or `#HIGH_INTENT`. A side panel on the web-app tracks this dynamically so admins can watch lead intent shift over time. 

### Stateful Conversation Memory
Because lead capture spans multiple messages (e.g. providing an email, then answering a follow-up question, then providing a name), the LangGraph dictionary state remembers fields that are fully extracted, preventing repetitive loops. A visual HUD maps progress linearly for the user until 100% data completion triggers `mock_lead_capture()`.

### Modular WhatsApp Interfacing
All agent states are indexed by `session_id`. Because the primary handler natively supports isolated threads, integrating this logic inside a Whatsapp / Meta API `/webhook` is practically 1-to-1 without rearchitecting the application.

---

<div align="center">
  <i>Developed for the ServiceHive ML Agent Challenge</i>
</div>
