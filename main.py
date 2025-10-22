"""
pdf_to_excel_rfp.py
-------------------
Pipeline:
1) Get text_with_context from your ContextAwarePDFExtractor (or pass text string).
2) Chunk the document while preserving page headings like '--- Page N ---'.
3) Send chunks to AzureOpenAI asking for strict JSON with the requested parameters.
4) Merge chunk-level outputs into a final parameter table.
5) Save to Excel with parameter, extracted_value, pages_found, clause_excerpt, confidence.

Usage:
    python pdf_to_excel_rfp.py --pdf sample.pdf --params params.json --out output.xlsx

Notes:
- Provide PARAMETERS as a JSON list (params.json) or edit the PARAMETERS list variable.
- Uses environment variables for Azure OpenAI credentials (see .env usage).
"""

import os
import json
import math
import textwrap
import argparse
from dotenv import load_dotenv
from typing import List, Dict, Any, Tuple
from openai import AzureOpenAI
import pandas as pd
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from tqdm import tqdm

load_dotenv()
# -------------------------------
# Configuration: chunking & model
# -------------------------------
CHUNK_CHAR_SIZE = 6000  # approx characters per chunk; tune per model token limits
OVERLAP_CHAR_SIZE = 300  # overlap to keep context between chunks
MAX_RETRIES = 3

# Set PARAMETERS here or load from JSON file (one per exact parameter name).
# Example short list — replace with your full 66-parameter list or load from file.


# -------------------------------
# Helper: LLM client init
# -------------------------------
def init_azure_client():
    """
    Expects the following env vars (see .env):
      - AZURE_OPENAI_API_KEY
      - AZURE_OPENAI_ENDPOINT
      - AZURE_OPENAI_API_VERSION
      - AZURE_OPENAI_DEPLOYMENT (optional; model/deployment name to use)
    """
   
    api_key = os.getenv("AZURE_OPENAI_KEY")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_version = os.getenv("AZURE_OPENAI_VERSION", "2024-05-01-preview")
    deployment = os.getenv("AZURE_DEPLOYMENT")  # optional; or pass model param in call

    if not api_key or not endpoint:
        raise EnvironmentError(
            "Missing Azure OpenAI credentials. Ensure AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT are set."
        )

    client = AzureOpenAI(api_key=api_key, azure_endpoint=endpoint, api_version=api_version)
    return client, deployment


# print(init_azure_client())

# -------------------------------
# Chunking utilities
# -------------------------------
def split_into_chunks(text: str, chunk_size: int = CHUNK_CHAR_SIZE, overlap: int = OVERLAP_CHAR_SIZE) -> List[Tuple[int,int,str]]:
    """
    Splits the document text into chunks with overlap.
    Returns list of (start_idx, end_idx, chunk_text).
    We try to split at page boundaries if pages are marked like '--- Page N ---'.
    """
    # If pages are explicit, split by pages first to keep page context intact.
    pages = []
    if '--- Page ' in text:
        # crude split on page markers
        raw_pages = text.split('--- Page ')
        for i, rp in enumerate(raw_pages):
            if not rp.strip():
                continue
            # rp starts like: '1 ---\n...'
            parts = rp.split('---', 1)
            if len(parts) == 2 and parts[0].strip().isdigit():
                page_num = int(parts[0].strip())
                page_text = parts[1]
            else:
                page_num = i+1
                page_text = rp
            pages.append((page_num, page_text.strip()))
        # join pages with markers preserved for chunking logic
        assembled = []
        offset = 0
        for pnum, ptext in pages:
            marker = f"--- Page {pnum} ---\n"
            assembled.append(marker + ptext + "\n\n")
            offset += len(marker) + len(ptext) + 2
        doc = "".join(assembled)
    else:
        doc = text

    n = len(doc)
    chunks = []
    start = 0
    while start < n:
        end = start + chunk_size
        if end >= n:
            end = n
        else:
            # try to break at newline or sentence boundary between start and end
            snippet = doc[start:end+200]  # small lookahead
            # prefer to cut at '\n\n' or '\n' or a period+space
            cut = None
            for sep in ['\n\n', '\n', '. ']:
                pos = snippet.rfind(sep)
                if pos != -1 and pos > chunk_size//2:
                    cut = start + pos + len(sep)
                    break
            if cut:
                end = cut
        chunk_text = doc[start:end].strip()
        chunks.append((start, end, chunk_text))
        start = max(end - overlap, end)  # ensure overlap but avoid infinite loop
    return chunks

# -------------------------------
# LLM prompt construction
# -------------------------------
PROMPT_SYSTEM = (
    "You are an expert contract analyst. You will be provided an excerpt from an RFP / tender document. "
    "Your job is to extract the requested parameters in strict JSON format. "
    "Only return valid JSON and nothing else. Do not include commentary."
)

PROMPT_INSTRUCTIONS_TEMPLATE = """
Instructions:
- For each parameter, find the all relevant clause(s) in the provided excerpt and return the value.
- If a parameter is not present in the excerpt, return null for that key.
- For each parameter value returned, include:
    - value: the extracted string (or array/object when appropriate)
    - pages: list of pages where you found it (if available)
    - excerpt: a short clause (<=250 characters) that supports the value
    - confidence: a number 0-1 indicating model confidence (give 0.3 for guesses, 0.7+ for confident extractions, 1.0 if exact match).
- Return EXACT JSON object with the parameter names as top-level keys (use EXACT KEY NAMES provided).
- Do not invent data.
- If multiple values appear, return them as an array under 'value'.
"""

def build_prompt(chunk_text: str, parameters: List[str]) -> str:
    param_list_text = "\n".join(f"- {p}" for p in parameters)
    prompt = (
        PROMPT_SYSTEM + "\n\n" +
        PROMPT_INSTRUCTIONS_TEMPLATE + "\n\n" +
        "Parameters to extract:\n" + param_list_text + "\n\n" +
        "Document excerpt (below):\n\n" +
        chunk_text + "\n\n" +
        "Return the JSON now."
    )
    return prompt

# -------------------------------
# LLM call with retry
# -------------------------------
@retry(wait=wait_exponential(min=1, max=10), stop=stop_after_attempt(MAX_RETRIES),
       retry=retry_if_exception_type(Exception))
def call_llm_for_chunk(client: AzureOpenAI, deployment: str, prompt: str, max_tokens: int = 1500) -> Dict[str, Any]:
    """
    Calls the AzureOpenAI chat completions or completions depending on API structure.
    We ask for strict JSON. Returns parsed JSON dict.
    """
    # Using chat.completions.create like earlier messages
    # Some Azure deployments use 'deployment' as model name; adjust if needed.
    kwargs = {
        "model": deployment if deployment else "gpt-4o",
        "messages": [
            {"role": "system", "content": PROMPT_SYSTEM},
            {"role": "user", "content": prompt}
        ],
        "max_completion_tokens": max_tokens
       
    }

    resp = client.chat.completions.create(**kwargs)
    content = resp.choices[0].message.content
    print(content)
    # Access content – adapt depending on response structure
    content = None
    try:
        content = resp.choices[0].message.content
    except Exception:
        # fallback for other shapes
        content = getattr(resp.choices[0].message, "content", str(resp))
    # parse the JSON text – be tolerant of minor issues
    text = content.strip()
    # some models may return code fences; strip them
    if text.startswith("```"):
        # remove fence
        parts = text.split("\n")
        # find first line after fence and last before fence end
        if parts[0].startswith("```"):
            text = "\n".join(parts[1:])
            if text.endswith("```"):
                text = text[: -3].strip()
    # parse JSON safely
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as e:
        # attempt to recover by finding first '{' ... last '}' slice
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(text[start:end+1])
            except Exception:
                raise ValueError(f"LLM returned invalid JSON and could not be parsed: {e}\n{text[:1000]}")
        else:
            raise ValueError(f"LLM returned non-JSON output: {text[:1000]}")
    return parsed

# -------------------------------
# Merge chunk-level results
# -------------------------------
def merge_chunk_results(chunk_results: List[Tuple[int,int,Dict[str,Any]]], parameters: List[str]) -> Dict[str, Dict[str,Any]]:
    """
    Merge multiple JSON responses from chunks into a final dict:
    For each parameter, collect candidate values with pages and excerpts.
    Strategy: pick the highest confidence; if tie, prefer longer/exact match.
    """
    aggregated = {p: [] for p in parameters}

    for start, end, parsed in chunk_results:
        for p in parameters:
            if p not in parsed or parsed[p] is None:
                continue
            entry = parsed[p]
            # standardize entry shape
            if isinstance(entry, dict) and "value" in entry:
                vals = entry["value"]
                pages = entry.get("pages", [])
                excerpt = entry.get("excerpt", "")
                confidence = float(entry.get("confidence", 0.5))
            else:
                # if parameter returned simple value
                vals = entry
                pages = []
                excerpt = ""
                confidence = 0.6
            # normalize values to list
            if not isinstance(vals, list):
                vals = [vals]
            for v in vals:
                aggregated[p].append({
                    "value": v,
                    "pages": pages,
                    "excerpt": excerpt,
                    "confidence": confidence,
                    "chunk_span": (start, end)
                })

    # choose best candidate per parameter
    final = {}
    for p, candidates in aggregated.items():
        if not candidates:
            final[p] = {"value": None, "pages": [], "excerpt": "", "confidence": 0.0}
            continue
        # pick by highest confidence, then longest value (heuristic)
        candidates.sort(key=lambda c: (c["confidence"], len(str(c["value"]))), reverse=True)
        best = candidates[0]
        final[p] = {
            "value": best["value"],
            "pages": best["pages"],
            "excerpt": best["excerpt"],
            "confidence": best["confidence"]
        }
    return final

# -------------------------------
# Save to Excel
# -------------------------------
def save_results_to_excel(result_dict: Dict[str, Dict[str,Any]], output_path: str):
    """
    Saves the final results to an Excel file with columns:
    Parameter | Extracted Value | Pages | Excerpt | Confidence
    """
    rows = []
    for param, meta in result_dict.items():
        rows.append({
            "Parameter": param,
            "Extracted Value": json.dumps(meta["value"], ensure_ascii=False) if isinstance(meta["value"], (dict, list)) else meta["value"],
            "Pages": ", ".join(map(str, meta.get("pages", []))) if meta.get("pages") else "",
            "Excerpt": meta.get("excerpt", ""),
            "Confidence": meta.get("confidence", 0.0)
        })
    df = pd.DataFrame(rows, columns=["Parameter", "Extracted Value", "Pages", "Excerpt", "Confidence"])
    df.to_excel(output_path, index=False)
    print(f"Saved results to {output_path}")

# -------------------------------
# Main pipeline
# -------------------------------
def run_pipeline_from_text(text_with_context: str, parameters: List[str], output_xlsx: str):
    client, deployment = init_azure_client()
    print("Splitting document into chunks...")
    chunks = split_into_chunks(text_with_context)
    print(f"Created {len(chunks)} chunks (approx).")

    chunk_results = []
    for start, end, chunk_text in tqdm(chunks, desc="Processing chunks"):
        print(start)
        print("---------------")
        print(end)
        print("------------")
        print(chunk_text)
        print("------------")
        prompt = build_prompt(chunk_text, parameters)
        print(prompt)
        parsed = call_llm_for_chunk(client, deployment, prompt)
        chunk_results.append((start, end, parsed))

    print("Merging chunk-level results...")
    final = merge_chunk_results(chunk_results, parameters)

    save_results_to_excel(final, output_xlsx)
    return final

# -------------------------------
# CLI and example usage
# -------------------------------
from pdf_data_extractor import ContextAwarePDFExtractor
def main():
    # Define file paths directly
    pdf_path = r"C:\Users\Pawan Pandey\Documents\HPCL document\HPL Docs\HPL Docs\Inputs\TenderDocumentTS1471.pdf"
    params_path = r"C:\Users\Pawan Pandey\Documents\HPL_development_work\hpl_dev\parameter.json"
    output_path = r"C:\Users\Pawan Pandey\Documents\HPL_development_work\hpl_dev\parameter.xlsx"

    # Load parameters
    with open(params_path, "r", encoding="utf-8") as f:
        parameters = json.load(f)

    # Extract data from PDF
    extractor = ContextAwarePDFExtractor(pdf_path)
    data = extractor.extract_all()
    text_with_context = data["text_with_context"]

    # Run the extraction pipeline
    final = run_pipeline_from_text(text_with_context, parameters, output_path)

    print("✅ Extraction complete! Data saved to:", output_path)


if __name__ == "__main__":
    main()