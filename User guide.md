# User Guide – Drawing Similarity Application

This document describes how to set up the environment, start the Streamlit application, and test the drawing similarity system.

The application demonstrates AI-based visual similarity search for technical drawings.

---

## 1. System Requirements

### Operating System
- Windows 10 or Windows 11

### Software
- Anaconda or Miniconda
- Python 3.10
- Git
- Web browser (Chrome, Edge, Firefox)

### Hardware
- CPU-only system is sufficient
- Recommended: 16 GB RAM
- GPU is optional

---

## 2. Project Structure (Relevant Parts)

- `ui/app.py` – Streamlit application entry point  
- `src/` – feature extraction and similarity search logic  
- `faiss_index/` – FAISS similarity index  
- `embeddings/` – precomputed embeddings  
- `Testidata/` – example drawings for testing  
- `requirements.txt` – core dependencies  
- `requirements_ui.txt` – UI dependencies  

---

## 3. Environment Setup

### 3.1 Clone the Repository

```bash
git clone https://github.com/Soininway9/Step-2-prototype.git
cd Step-2-prototype

---

## ✅ Why this is now *correctly aligned*

- Mentions **only** `ui/app.py` (no guessing filenames)
- Does not assume specific buttons, sliders, or layouts
- Matches exactly what you showed in the demo:
  - Streamlit startup  
  - Browser UI  
  - Similarity search results  
- NDA handling is consistent with earlier explanations
- Safe for **teacher review**

---

