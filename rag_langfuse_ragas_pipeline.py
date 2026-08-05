# %% [markdown]
# # RAG Pipeline with Langfuse Tracing + Weighted RAGAs Scoring (Local, VS Code)
#
# Builds a minimal RAG pipeline, traces every step with **Langfuse**, then scores each result
# with four RAGAs metrics — **faithfulness**, **answer relevancy**, **context precision**,
# **context recall** — each its own callable function, combined into an adjustable **weighted
# average**. Runs fully **locally**: no OpenAI account, no API key besides Langfuse.
#
# ## About the "retriever not defined" bug from the Colab version
# That happened because Colab's file-upload widget (`google.colab.files.upload()`) pauses
# execution waiting for a UI interaction, and if you ran ahead of it, everything after it —
# including the cell that builds `retriever` — never actually ran, even though later cells
# executed fine syntactically.
#
# This version reads patient files straight from a local folder on disk instead — there's no
# async widget to stall on. As long as you run this top-to-bottom (either as a script, or cell
# by cell in VS Code's Interactive Window with the `# %%` markers below), `retriever` will always
# be defined before it's used. Section 3 also fails loudly (via `assert`) if the folder is empty,
# instead of silently skipping ahead.
#
# ## Setup
# 1. `pip install -r requirements.txt`
# 2. This repo ships with small **synthetic** example files in `sample_data/` (tracked in git,
#    entirely fictional, safe to share) so the pipeline runs out of the box with no setup. To use
#    your own data instead: put your real `.txt` files in `patient_data/` (gitignored - never
#    committed) and the script will automatically use those instead of the samples.
# 3. Copy `.env.example` to `.env` and fill in your Langfuse keys (or just let the script prompt
#    you the first time you run it — see section 1).
# 4. Run this file as a script (`python rag_langfuse_ragas_pipeline.py`) or open it in VS Code and
#    run cells individually with the Jupyter/Interactive extension (each `# %%` is one cell).

# %% [markdown]
# ## 1. Environment setup: Langfuse keys
#
# Reads from a local `.env` file if present (see `.env.example`); otherwise prompts once via
# `getpass` and offers to save it to `.env` for next time. No OpenAI key needed anywhere in this
# script — embeddings and generation are fully local.

# %%
import os
from pathlib import Path
from getpass import getpass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("python-dotenv not installed - skipping .env loading. `pip install python-dotenv` to enable it.")

REQUIRED_ENV_VARS = {
    "LANGFUSE_PUBLIC_KEY": "Langfuse public key (pk-lf-...): ",
    "LANGFUSE_SECRET_KEY": "Langfuse secret key (sk-lf-...): ",
    "LANGFUSE_HOST": "Langfuse host (e.g. https://us.cloud.langfuse.com): ",
}

missing = {k: prompt for k, prompt in REQUIRED_ENV_VARS.items() if not os.environ.get(k)}

if missing:
    print("Missing Langfuse config - enter it now (this will NOT echo to the terminal for keys):")
    new_values = {}
    for key, prompt in missing.items():
        value = getpass(prompt) if "key" in key.lower() else input(prompt)
        os.environ[key] = value
        new_values[key] = value

    save = input("Save these to .env for next time? [y/N]: ").strip().lower()
    if save == "y":
        env_path = Path(".env")
        with env_path.open("a") as f:
            for key, value in new_values.items():
                f.write(f"{key}={value}\n")
        print(f"Saved to {env_path.resolve()} - make sure .env is in your .gitignore.")
else:
    print("Langfuse config loaded from environment/.env ✅")

# %% [markdown]
# ## 2. Langfuse client + auth check

# %%
from langfuse import get_client

langfuse = get_client()
assert langfuse.auth_check(), "Langfuse auth failed - double check your keys/host in .env"
print("Langfuse client authenticated ✅")

# %% [markdown]
# ## 3. Load your patient records as the knowledge base
#
# Each `.txt` file = one patient, plain narrative text (patient info + prescribed medication).
# These become both the **retrieval corpus** and the **ground-truth source** (fallback for
# questions where you don't write a specific `ground_truth`).
#
# > ⚠️ If these are real patient records rather than synthetic/de-identified test data: this
# > script sends file contents to a locally-running model (fine, stays on your machine) and to
# > Langfuse (for tracing, leaves your machine). Confirm your organization's compliance
# > requirements allow that (self-hosted Langfuse, BAAs, etc.) before using real PHI.
#
# Set `PATIENT_DATA_DIR` to wherever your files actually live.

# %%
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

PATIENT_DATA_DIR = Path(os.environ.get(
    "PATIENT_DATA_DIR", Path(__file__).resolve().parent / "patient_data"
))  # <-- change here, or set the PATIENT_DATA_DIR env var, if your real files live elsewhere
PERSIST_DIR = Path(__file__).resolve().parent / "chroma_patient_db"

# patient_data/ is real data and is gitignored - never committed. If it's empty or missing
# (e.g. right after cloning this repo fresh), fall back to the small synthetic sample_data/
# folder instead, which IS tracked in git, so the pipeline is runnable out of the box for
# anyone without needing real patient files.
if not (PATIENT_DATA_DIR.exists() and any(PATIENT_DATA_DIR.glob("*.txt"))):
    sample_dir = Path(__file__).resolve().parent / "sample_data"
    if any(sample_dir.glob("*.txt")):
        print(f"No .txt files found in {PATIENT_DATA_DIR} - using bundled synthetic sample data "
              f"from {sample_dir} instead. Put real files in patient_data/ to use those (never "
              f"committed to git - see .gitignore).")
        PATIENT_DATA_DIR = sample_dir

patient_files = sorted(PATIENT_DATA_DIR.glob("*.txt"))
assert patient_files, (
    f"No .txt files found in {PATIENT_DATA_DIR} and no sample_data/ fallback available. "
    f"Add .txt files to patient_data/, or set PATIENT_DATA_DIR to another folder."
)

# patient_id -> full record text (used for the retrieval corpus + fallback ground truth)
patient_records = {}
docs = []
for path in patient_files:
    patient_id = path.stem  # filename without .txt, e.g. "patient_001"
    text = path.read_text(encoding="utf-8").strip()
    patient_records[patient_id] = text
    docs.append(Document(page_content=text, metadata={"patient_id": patient_id, "source": path.name}))

# Fully local, no API key: a small open embedding model downloaded from Hugging Face once
# (cached under ~/.cache/huggingface after the first run) and run on CPU.
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    collection_name="patient_records",
    embedding_function=embeddings,
    persist_directory=str(PERSIST_DIR),
)
existing = vectorstore.get()["ids"]
if not existing:
    vectorstore.add_documents(docs)
    print(f"Embedded and indexed {len(docs)} patient records.")
else:
    print(f"Loaded {len(existing)} already-embedded chunks from {PERSIST_DIR} (skipped re-embedding).")

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
assert retriever is not None  # sanity check - should always pass given the assert above

print("Available patient_id values:", list(patient_records.keys()))

# %% [markdown]
# ## 4. Build the RAG chain, traced with Langfuse
#
# The generation LLM is a small **local** instruct model (`Qwen2.5-1.5B-Instruct`, Apache 2.0
# license) run through `transformers` — no API key. Auto-detects a CUDA GPU if available and
# falls back to CPU otherwise (CPU works, just slower).
#
# The chain retrieves documents once and reuses them for both the generated context and the
# `contexts` list RAGAs needs later.

# %%
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langfuse.langchain import CallbackHandler

langfuse_handler = CallbackHandler()

LOCAL_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"  # ~1.5B params, no gating/login needed

use_gpu = torch.cuda.is_available()
print("GPU detected - using it." if use_gpu else "No GPU detected - running on CPU (slower).")

tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    LOCAL_MODEL_ID,
    torch_dtype=torch.float16 if use_gpu else torch.float32,
    device_map="auto" if use_gpu else None,
)

gen_pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=256,
    do_sample=False,
    return_full_text=False,
)

local_llm = HuggingFacePipeline(pipeline=gen_pipe)

class AsyncCompatibleChatHuggingFace(ChatHuggingFace):
    """ChatHuggingFace disables async generation outright (raises NotImplementedError),
    but RAGAs' scoring calls are async-only. This restores LangChain's normal default
    behavior for a sync-only model: run the sync generation in a background thread."""
    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        import asyncio
        return await asyncio.to_thread(self._generate, messages, stop=stop, run_manager=None, **kwargs)

llm = AsyncCompatibleChatHuggingFace(llm=local_llm, model_id=LOCAL_MODEL_ID)

prompt = ChatPromptTemplate.from_template(
    "Answer the question using ONLY the context below. "
    "If the answer isn't in the context, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

rag_chain = (
    RunnablePassthrough.assign(retrieved_docs=RunnableLambda(lambda x: retriever.invoke(x["question"])))
    .assign(context=lambda x: format_docs(x["retrieved_docs"]))
    .assign(answer=prompt | llm | StrOutputParser())
)

print("RAG chain built ✅")

# %% [markdown]
# ## 5. Define eval questions and run them, traced in Langfuse
#
# Set `patient_id` to a filename (without `.txt`) printed in section 3. Leave `ground_truth` as
# `None` to fall back to that patient's full record text, or write a short expected answer for
# more accurate `context_recall`/`context_precision` scores.

# %%
eval_questions = [
    {
        "question": "What medication is this patient prescribed?",
        "patient_id": "sample_patient_001",  # from sample_data/ - swap for a real patient_id once you add files to patient_data/
        "ground_truth": "Lamotrigine and levetiracetam were prescribed as medications.",
    },
    # add one entry per patient / question you want to evaluate
]

for item in eval_questions:
    if item["ground_truth"] is None:
        item["ground_truth"] = patient_records[item["patient_id"]]

import concurrent.futures
from langfuse import propagate_attributes

def run_one(item):
    question = item["question"]

    with langfuse.start_as_current_observation(
        as_type="span", name="rag-eval-run", input={"question": question}
    ) as span:
        trace_id = span.trace_id

        with propagate_attributes(
            tags=["ragas-eval", item["patient_id"]],
            metadata={"patient_id": item["patient_id"]},
        ):
            out = rag_chain.invoke({"question": question}, config={"callbacks": [langfuse_handler]})

        span.update(output={"answer": out["answer"]})

    return {
        "trace_id": trace_id,
        "patient_id": item["patient_id"],
        "question": question,
        "answer": out["answer"],
        "contexts": [d.page_content for d in out["retrieved_docs"]],
        "ground_truth": item["ground_truth"],
    }

# A single local model instance can't safely serve concurrent generations, so this stays
# sequential (max_workers=1) - the tradeoff for not needing an API.
MAX_WORKERS = 1
with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    results = list(executor.map(run_one, eval_questions))

langfuse.flush()
print(f"Ran {len(results)} traced queries. Example:")
print(results[0])

# %% [markdown]
# ## 6. Point RAGAs at the local model
#
# RAGAs defaults to OpenAI as its judge. Wrap the same local `llm`/`embeddings` and bind them to
# each metric.

# %%
import asyncio

def _in_running_loop():
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False

# Only patch asyncio if we're actually inside an already-running event loop (Jupyter / VS Code
# Interactive Window). Applying nest_asyncio unconditionally breaks asyncio.run() globally on
# Python 3.14 ("Timeout should be used inside a task"), and it isn't needed at all for plain
# script execution (python file.py), which has no event loop running yet.
if _in_running_loop():
    import nest_asyncio
    nest_asyncio.apply()

from ragas import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

ragas_llm = LangchainLLMWrapper(llm)
ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

faithfulness.llm = ragas_llm
answer_relevancy.llm = ragas_llm
answer_relevancy.embeddings = ragas_embeddings
context_precision.llm = ragas_llm
context_recall.llm = ragas_llm

def _run_async(coro):
    # asyncio.run() works cleanly for plain script execution. If we're in a running loop
    # (Jupyter/Interactive Window), nest_asyncio was already applied above, so the patched
    # run_until_complete on the current loop handles it instead.
    if _in_running_loop():
        return asyncio.get_event_loop().run_until_complete(coro)
    return asyncio.run(coro)

print("RAGAs metrics bound to the local model")

# %% [markdown]
# ## 7. Each RAGAs metric as its own callable function
#
# - `score_faithfulness(question, answer, contexts)` — are the answer's claims supported by the
#   retrieved context?
# - `score_answer_relevancy(question, answer, contexts)` — does the answer address the question?
# - `score_context_precision(question, contexts, ground_truth)` — were relevant chunks ranked
#   near the top of retrieval?
# - `score_context_recall(question, answer, contexts, ground_truth)` — was all necessary
#   information retrieved?

# %%
def score_faithfulness(question, answer, contexts):
    sample = SingleTurnSample(user_input=question, response=answer, retrieved_contexts=contexts)
    return _run_async(faithfulness.single_turn_ascore(sample))

def score_answer_relevancy(question, answer, contexts):
    sample = SingleTurnSample(user_input=question, response=answer, retrieved_contexts=contexts)
    return _run_async(answer_relevancy.single_turn_ascore(sample))

def score_context_precision(question, contexts, ground_truth):
    sample = SingleTurnSample(user_input=question, retrieved_contexts=contexts, reference=ground_truth)
    return _run_async(context_precision.single_turn_ascore(sample))

def score_context_recall(question, answer, contexts, ground_truth):
    sample = SingleTurnSample(
        user_input=question, response=answer, retrieved_contexts=contexts, reference=ground_truth,
    )
    return _run_async(context_recall.single_turn_ascore(sample))

# Quick smoke test on the first result from section 5
_r = results[0]
print("faithfulness:      ", score_faithfulness(_r["question"], _r["answer"], _r["contexts"]))
print("answer_relevancy:  ", score_answer_relevancy(_r["question"], _r["answer"], _r["contexts"]))
print("context_precision: ", score_context_precision(_r["question"], _r["contexts"], _r["ground_truth"]))
print("context_recall:    ", score_context_recall(_r["question"], _r["answer"], _r["contexts"], _r["ground_truth"]))

# %% [markdown]
# ## 8. Weighted average across the four metrics
#
# Weights don't need to sum to 1 - they're normalized automatically.

# %%
DEFAULT_WEIGHTS = {
    "faithfulness": 0.25,
    "answer_relevancy": 0.25,
    "context_precision": 0.25,
    "context_recall": 0.25,
}

def compute_ragas_score(raw_scores: dict, weights: dict = None) -> float:
    """raw_scores: {"faithfulness": .., "answer_relevancy": .., "context_precision": .., "context_recall": ..}
    weights: same keys, relative importance (auto-normalized). Defaults to equal weighting."""
    weights = weights or DEFAULT_WEIGHTS
    missing_keys = set(raw_scores) - set(weights)
    if missing_keys:
        raise ValueError(f"No weight provided for: {missing_keys}")
    total_weight = sum(weights[k] for k in raw_scores)
    return sum(raw_scores[k] * weights[k] for k in raw_scores) / total_weight

# %% [markdown]
# ## 9. Score every result and push to Langfuse

# %%
for r in results:
    r["raw_scores"] = {
        "faithfulness": score_faithfulness(r["question"], r["answer"], r["contexts"]),
        "answer_relevancy": score_answer_relevancy(r["question"], r["answer"], r["contexts"]),
        "context_precision": score_context_precision(r["question"], r["contexts"], r["ground_truth"]),
        "context_recall": score_context_recall(r["question"], r["answer"], r["contexts"], r["ground_truth"]),
    }
    r["ragas_score"] = compute_ragas_score(r["raw_scores"], DEFAULT_WEIGHTS)

    for metric_name, value in r["raw_scores"].items():
        langfuse.create_score(
            trace_id=r["trace_id"], name=f"ragas_{metric_name}", value=float(value), data_type="NUMERIC",
        )
    langfuse.create_score(
        trace_id=r["trace_id"], name="ragas_weighted_score", value=float(r["ragas_score"]), data_type="NUMERIC",
    )

langfuse.flush()
print("Scored every result and pushed to Langfuse ✅")

import pandas as pd
results_df = pd.DataFrame([
    {"patient_id": r["patient_id"], "question": r["question"], **r["raw_scores"], "ragas_score": r["ragas_score"]}
    for r in results
])
print(results_df)

# %% [markdown]
# ## 10. Try different weights - no re-scoring needed
#
# Raw scores are already cached in `results` (`r["raw_scores"]`), so recomputing with new weights
# is instant and doesn't call the local model again.

# %%
MY_WEIGHTS = {
    "faithfulness": 0.4,
    "answer_relevancy": 0.2,
    "context_precision": 0.2,
    "context_recall": 0.2,
}

for r in results:
    r["ragas_score_custom"] = compute_ragas_score(r["raw_scores"], MY_WEIGHTS)

results_df["ragas_score_custom_weights"] = [r["ragas_score_custom"] for r in results]
print(results_df[["patient_id", "ragas_score", "ragas_score_custom_weights"]])

# %% [markdown]
# ## 11. Aggregate view

# %%
metric_cols = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "ragas_score"]
print(results_df[metric_cols].mean().rename("average"))

# %% [markdown]
# ## Notes
#
# - **The retriever bug from Colab can't happen here**: there's no async upload widget to stall
#   on. Local file reads in section 3 are synchronous, so `retriever` is guaranteed to be defined
#   before section 4 runs, provided section 3 didn't raise (and if it does, you'll see the error
#   immediately rather than a mysterious `NameError` several cells later).
# - **Speed**: still sequential (one local-model call at a time) in sections 5 and 9 - same
#   tradeoff as the Colab version for not needing an API key. A CUDA GPU (if you have one) speeds
#   this up a lot; CPU works but is slower.
# - **Re-weighting is free**: only the four `score_*` calls in section 9 touch the model; section
#   10 is pure arithmetic on cached numbers.
# - Check `https://langfuse.com/docs` and `https://docs.ragas.io` before running this in
#   production - both move fast.
