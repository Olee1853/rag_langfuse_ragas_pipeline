# RAG Pipeline with Langfuse Tracing + Weighted RAGAs Scoring (Local)

A RAG pipeline over your own `.txt` records that:

- Answers questions using a **local** embedding model + a **local** small LLM (no OpenAI account needed)
- Traces every run in **Langfuse** (retrieval + generation)
- Scores each answer with four **RAGAs** metrics — faithfulness, answer relevancy, context precision, context recall — each callable on its own
- Combines those four into a single **weighted score** you can re-tune instantly, without re-running the model

## What you need

- Python 3.11 or 3.12 (see [Python version](#python-version) below — 3.14 is not recommended)
- A free [Langfuse](https://cloud.langfuse.com) account with a project's Public/Secret API keys
- No OpenAI account or API key — everything else runs locally

## Project structure

```
.
├── rag_langfuse_ragas_pipeline.py   # main script
├── requirements.txt
├── .env.example                     # copy to .env and fill in your Langfuse keys
├── sample_data/                     # tracked in git - small synthetic examples, safe to share
├── patient_data/                    # gitignored - put your real .txt records here instead
└── chroma_patient_db/               # auto-created on first run - local vector store cache
```

**Real patient data never goes to GitHub.** The script automatically uses whatever's in
`patient_data/` if that folder has `.txt` files in it; otherwise it falls back to the synthetic
examples in `sample_data/` so the pipeline still runs for anyone who clones the repo. `patient_data/`
is listed in `.gitignore`, so files you drop in there stay local only.

## Setup

1. **Create a virtual environment** (see [Python version](#python-version) for why 3.11/3.12 is recommended over whatever `python3` points to by default on your system):
   ```bash
   python3.12 -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   ```

2. **Install dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Data**: the repo already includes `sample_data/` (synthetic, fictional) so you can run the
   pipeline immediately with no setup. To use your own real records instead: create a
   `patient_data/` folder next to the script and drop your `.txt` files there, one file per
   record — the script will automatically prefer that folder over `sample_data/`, and it's
   gitignored so those files never get committed.

   > ⚠️ If you use real patient records rather than synthetic/de-identified test data: this script sends file contents to a locally-running model (stays on your machine) and to Langfuse (leaves your machine, for tracing). Confirm your organization's compliance requirements allow that before using real PHI.

4. **Configure Langfuse keys**: copy `.env.example` to `.env` and fill in your real values from your Langfuse project's Settings → API Keys page (get the exact `LANGFUSE_HOST` from there too — US and EU projects use different hosts). If you skip this, the script will prompt you for the keys the first time you run it and offer to save them to `.env` for next time.

   **Never commit `.env` with real keys in it** — make sure it's in your `.gitignore`.

5. **Set your eval questions**: open `rag_langfuse_ragas_pipeline.py`, find `eval_questions` in section 5, and replace the placeholder with real questions referencing real `patient_id` values. The script prints the available IDs (from your files in `patient_data/`) right after loading them in section 3 — run once, check that output, then fill in `eval_questions` for real.

## Running

```bash
python rag_langfuse_ragas_pipeline.py
```

Or, in VS Code with the Python/Jupyter extension installed: open the file and click "Run Cell" above any `# %%` block to step through it interactively, or "Run All Cells" at the top.

**First run will be slow** — it downloads the embedding model and the local LLM (a few GB total) from Hugging Face. They're cached afterward (`~/.cache/huggingface`), so later runs skip this.

## What each section does

| Section | What it does |
|---|---|
| 1–2 | Load/prompt for Langfuse keys, verify auth |
| 3 | Load your `.txt` files, build a local vector store (persisted to `chroma_patient_db/`) |
| 4 | Build the local LLM + RAG chain, traced via Langfuse |
| 5 | Run your `eval_questions` through the chain, one trace per question |
| 6 | Point RAGAs at the same local model (it defaults to OpenAI otherwise) |
| 7 | Four standalone scoring functions: `score_faithfulness`, `score_answer_relevancy`, `score_context_precision`, `score_context_recall` |
| 8 | `compute_ragas_score(raw_scores, weights)` — weighted average, weights auto-normalized |
| 9 | Score every result, push all five scores (four metrics + weighted total) to each Langfuse trace |
| 10 | Re-weight and recompute instantly, using cached scores — no model calls |
| 11 | Aggregate summary table |

## Adjusting weights

Raw per-metric scores are cached on each result (`r["raw_scores"]`), so you can experiment freely with `MY_WEIGHTS` in section 10 (or call `compute_ragas_score()` yourself anywhere) without re-running any model inference. Weights don't need to sum to 1 — they're normalized automatically.

## Speed & quality notes

- Everything runs **sequentially**, one local-model call at a time (`MAX_WORKERS = 1`) — a single local model instance can't safely serve concurrent generations the way an API can. This is the main tradeoff for not needing an API key.
- A CUDA GPU speeds this up significantly if you have one; the script auto-detects and uses it. CPU works, just slower.
- RAGAs scores from a small (1.5B) local judge model are noisier than what you'd get from a larger hosted model — treat them as directional, not precise.
- Start with a small `eval_questions` list (2–3 patients) to confirm everything works before scaling up.
- Writing short, specific `ground_truth` strings per question (instead of relying on the full-record fallback) makes `context_recall`/`context_precision` both faster and more accurate.

## Troubleshooting

**`NameError: name 'retriever' is not defined`**
Section 3 (which defines `retriever`) didn't finish running before section 4/5 ran. Run the file top to bottom in order — if running cell-by-cell in VS Code, don't skip ahead. Check what's actually defined with:
```python
for name in ["patient_records", "retriever", "rag_chain"]:
    print(name, "defined" if name in dir() else "MISSING")
```

**`ModuleNotFoundError: No module named 'langchain_community.chat_models.vertexai'`**
A `ragas` internal import expects an older `langchain-community`. Fix:
```bash
pip uninstall -y ragas langchain-community
pip install ragas==0.3.9 "langchain-community<0.4"
```

**`RuntimeError: Timeout should be used inside a task"` / asyncio errors on Python 3.14**
`nest_asyncio` (used to let RAGAs' async scoring calls run synchronously) has a known incompatibility with Python 3.14. The current script only applies it when actually needed (inside Jupyter/Interactive Window) and uses plain `asyncio.run()` otherwise, which avoids this. If you still hit asyncio errors, the more durable fix is using Python 3.11 or 3.12 for the venv instead — see below.

**`NotImplementedError: async generation is not supported with HuggingFacePipeline`**
`ChatHuggingFace` disables async generation by default, but RAGAs' scoring calls are async-only. The script works around this with a small subclass (`AsyncCompatibleChatHuggingFace`) that runs the sync generation in a background thread when called asynchronously. This is already included — if you see this error, you may be running an older copy of the script.

**Something else entirely**
Check `pip show ragas` and `pip show langchain-community` match `requirements.txt` exactly. A lot of the issues above stem from partial/mismatched installs — if in doubt, rebuild the venv from scratch:
```bash
deactivate
rm -rf venv
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install --no-cache-dir -r requirements.txt
```

## Python version

Python 3.14 is very new, and a few packages in this stack (`nest_asyncio` in particular) haven't fully caught up to it yet. If you have Python 3.11 or 3.12 available, creating the venv with one of those instead sidesteps that whole category of issue:
```bash
python3.12 -m venv venv
```
Check what you have installed with `ls /Library/Frameworks/Python.framework/Versions/` (macOS) or `py -0` (Windows), or install one via [python.org](https://www.python.org/downloads/) if needed.

## Next steps

- In the Langfuse UI, open **Traces**, filter by the `ragas-eval` tag or a `patient_id`, and open a trace to see all five `ragas_*` scores attached alongside the full retriever + LLM call.
- If you later get access to a hosted LLM API, swapping `llm`/`embeddings` in section 6 to that provider (keeping the four functions and weighting logic unchanged) will make RAGAs judging noticeably more reliable.
- For production use, replace the fixed `eval_questions` list with a sampler that pulls a percentage of real traces from Langfuse instead of a static set.
- Docs move fast — check `https://langfuse.com/docs`, `https://docs.ragas.io`, and `https://huggingface.co/docs/transformers` if something here goes stale.
