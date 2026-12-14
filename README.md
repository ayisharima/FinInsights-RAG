# FinInsights-RAG 
An advanced RAG system for deep financial analysis of SEC/NSE filings.

## Key Features
- **High-Fidelity Parsing:** Uses LlamaParse to accurately interpret complex financial tables.
- **Hybrid Data Support:** Processes both PDF annual reports and Text earnings transcripts.
- **Evidence-Based:** Every answer includes citations and relevance scores from the source files.
- **Cost-Effective:** Uses local embeddings (BGE-Small) and Groq's free tier for 0 operational cost.

## Tech Stack
- **Framework:** LlamaIndex
- **LLM:** Groq (`openai/gpt-oss-120b` by default, configurable)
- **Embedding:** HuggingFace BGE-Small (`BAAI/bge-small-en-v1.5`, runs locally)
- **UI:** Streamlit

## Setup

The document index is already built and included in `storage/`, so you only need a Groq API key to run the app.

**Requirements:** Python 3.12 (tested), and a free Groq API key from [console.groq.com](https://console.groq.com/keys).

1. **Clone the repo**
   ```bash
   git clone https://github.com/ayisharima/FinInsights-RAG.git
   cd FinInsights-RAG
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv env
   # Windows
   env\Scripts\activate
   # macOS / Linux
   source env/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   This installs PyTorch, so it can take a few minutes. The embedding model (about 130 MB) downloads automatically on first run.

4. **Add your API key.** Create a file named `.env` in the project folder:
   ```
   GROQ_API_KEY=your_key_here
   ```
   Optionally, add `GROQ_MODEL=<model id>` to use a different Groq model. The default is `openai/gpt-oss-120b`.

5. **Run the app**
   ```bash
   streamlit run app.py
   ```
   It opens at http://localhost:8501.

### Deploying to Streamlit Community Cloud
Deploy the repo with `app.py` as the main file, then add your key under **App settings → Secrets**:
```toml
GROQ_API_KEY = "your_key_here"
```
The app reads `st.secrets` first and falls back to `.env` or environment variables, so the same code works locally and in the cloud.

### Rebuilding the index (optional)
Only needed if you add or change files in `dataset/`. PDFs are parsed with LlamaParse, which needs a LlamaCloud key in `.env`:
```
LLAMA_CLOUD_API_KEY=your_llamacloud_key
```
Then, from the project folder:
```bash
python src/ingestion.py
```
This overwrites the contents of `storage/`.

### Troubleshooting
- **`model ... does not exist`**: Groq has retired that model. Set `GROQ_MODEL` to a current one from [Groq's model list](https://console.groq.com/docs/models).
- **Windows: `DLL load failed ... An Application Control policy has blocked this file`**: Windows Smart App Control is blocking compiled Python packages. Turn it off in *Windows Security → App & browser control → Smart App Control*, or run the project in WSL.

  ## Sample Questions
- What was NVIDIA's total revenue for fiscal year 2025, and what percentage of that came from Data Center sales?
- Compare the Research and Development (R&D) expenses of Tata Motors between 2023 and 2024
- How does Apple describe the impact of global supply chain constraints on its product margins?
