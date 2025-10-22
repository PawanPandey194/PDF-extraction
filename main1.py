"""
pdf_to_excel_rfp_3chunks.py
---------------------------
Optimized for OpenAI 5-mini (GPT-4o-mini):
- Splits PDF text into 2–3 large chunks
- Sends each chunk with all parameters
- Merges results into one Excel sheet
"""

import os
import json
import math
from dotenv import load_dotenv
from openai import AzureOpenAI
import pandas as pd
from tqdm import tqdm
from typing import List, Dict, Any

from pdf_data_extractor import ContextAwarePDFExtractor

# -------------------------------
# CONFIGURATION
# -------------------------------
load_dotenv()

CHUNK_COUNT = 30    # Split into roughly 3 chunks
MAX_COMPLETION_TOKENS = 2000
MAX_RETRIES = 2





PROMPT_SYSTEM = (
    "You are an expert tender and contract analyst. "
    "You will receive part of an RFP document. "
    "Extract all required parameters as structured JSON. "
    "Return only valid JSON and nothing else.Do not include commentary."
)

PROMPT_INSTRUCTIONS_TEMPLATE = """

You are an expert document analysis assistant specializing in extracting structured information from RFP and tender documents.

Your task is to read the provided RFP/Tender text carefully and extract all information related to the parameters listed below. The extracted information must include all relevant and repetitive references (if the same parameter appears in multiple clauses, all clauses must be included).

### GUIDELINES

1. **Input**: You will receive:
   - The full or partial RFP/Tender text.
   - A list of parameters (e.g., "Eligibility Criteria", "Bid Submission Deadline", "Payment Terms", etc.).

2. **Output Format**: Provide the result strictly in **valid JSON**, where:
   - Each **key** is one of the given parameters.
   - Each **value** is a list or paragraph of all relevant and extracted information from the document for that parameter.
   - If multiple clauses or occurrences are found for the same parameter, **include all of them** in the value (do not merge or summarize unless instructed).

3. **Output Example:**
{
"Eligibility Criteria": [
clause number1-"The bidder must have a minimum annual turnover of INR 10 crores in each of the last three financial years.",
clause number2-"Joint ventures are allowed provided each partner meets 50 percent of the technical experience criteria."
],
}
4. **Extraction Rules**:
- Be **comprehensive** — capture the **entire relevant clause or paragraph** that mentions the parameter.
- If a parameter or a synonym is mentioned indirectly, include it as well.
- If no information is found, return an **empty list** for that parameter.
- Maintain **original wording** of the document (do not paraphrase).
- Ensure **JSON validity** (no comments, trailing commas, or invalid syntax).

5. **Tone & Accuracy**:
- Do not interpret or infer meaning; simply **extract relevant text as-is**.
- Focus on **precision and completeness**.
"""

# -------------------------------
# AZURE CLIENT INITIALIZATION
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


# -------------------------------
# CHUNK SPLITTING (2–3 large parts)
# -------------------------------
def split_into_large_chunks(text: str, chunk_count: int = CHUNK_COUNT) -> List[str]:
    n = len(text)
    chunk_size = math.ceil(n / chunk_count)
    chunks = []
    for i in range(0, n, chunk_size):
        chunks.append(text[i:i + chunk_size])
    return chunks

# -------------------------------
# PROMPT CREATION
# -------------------------------
def build_prompt(chunk_text: str, parameters: List[str]) -> str:
    param_list_text = "\n".join(f"- {p}" for p in parameters)
    return (
        PROMPT_SYSTEM + "\n\n" +
        PROMPT_INSTRUCTIONS_TEMPLATE + "\n\n" +
        "Parameters to extract:\n" + param_list_text + "\n\n" +
        "RFP/Tender Document Text\n" + chunk_text + "\n\nReturn JSON now."
    )

# -------------------------------
# LLM CALL FUNCTION
# -------------------------------
def call_llm_for_chunk(client: AzureOpenAI, deployment: str, prompt: str) -> Dict[str, Any]:
    kwargs = {
        "model": deployment if deployment else "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": PROMPT_SYSTEM},
            {"role": "user", "content": prompt}
        ],
        "max_completion_tokens": MAX_COMPLETION_TOKENS
    }
   
    resp = client.chat.completions.create(**kwargs)
    print(resp,"resp")
    text = resp.choices[0].message.content.strip()
    print(text,"text")
    
    # Clean fences if present
    if text.startswith("```"):
        text = text.strip("`").replace("json", "").strip()

    # Safe JSON parsing
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            parsed = json.loads(text[start:end+1])
        else:
            raise ValueError(f"LLM did not return valid JSON:\n{text[:500]}")
    return parsed

# -------------------------------
# MERGE RESULTS
# -------------------------------
def merge_chunk_results(results: List[Dict[str, Any]], parameters: List[str]) -> Dict[str, Any]:
    merged = {}
    for param in parameters:
        best = None
        best_conf = -1
        for chunk in results:
            entry = chunk.get(param)
            if not entry:
                continue
            conf = float(entry.get("confidence", 0))
            if conf > best_conf:
                best = entry
                best_conf = conf
        merged[param] = best or {"value": None, "pages": [], "excerpt": "", "confidence": 0.0}
    return merged

# -------------------------------
# SAVE TO EXCEL
# -------------------------------
def save_results_to_excel(result_dict: Dict[str, Any], output_path: str):
    rows = []
    for p, meta in result_dict.items():
        rows.append({
            "Parameter": p,
            "Extracted Value": json.dumps(meta["value"], ensure_ascii=False) if isinstance(meta["value"], (dict, list)) else meta["value"],
            "Pages": ", ".join(map(str, meta.get("pages", []))) if meta.get("pages") else "",
            "Excerpt": meta.get("excerpt", ""),
            "Confidence": meta.get("confidence", 0.0)
        })
    pd.DataFrame(rows).to_excel(output_path, index=False)
    print(f"✅ Results saved to {output_path}")

# -------------------------------
# MAIN PIPELINE
# -------------------------------
def run_pipeline(pdf_path: str, params_path: str, output_path: str):
    client, deployment = init_azure_client()

    # Load parameters
    with open(params_path, "r", encoding="utf-8") as f:
        parameters = json.load(f)

    # Extract PDF text
    extractor = ContextAwarePDFExtractor(pdf_path)
    data = extractor.extract_all()
    text_with_context = data["text_with_context"]

    # Split into 2–3 large chunks
    chunks = split_into_large_chunks(text_with_context)
    print(f"Document split into {len(chunks)} chunks.")

    # Process each chunk
    chunk_results = []
    for i, chunk in enumerate(tqdm(chunks, desc="Processing chunks")):
        prompt = build_prompt(chunk, parameters)
        # with open("output.txt", "a", encoding="utf-8") as file:
        #     file.write(prompt)
        parsed = call_llm_for_chunk(client, deployment, prompt)
        chunk_results.append(parsed)

    with open("output.json", "w", encoding="utf-8") as f:
        json.dump(chunk_results, f, indent=4, ensure_ascii=False)
    # Merge results
    final = merge_chunk_results(chunk_results, parameters)
    save_results_to_excel(final, output_path)

# -------------------------------
# ENTRY POINT
# -------------------------------
if __name__ == "__main__":
    pdf_path = r"C:\Users\Pawan Pandey\Documents\HPCL document\HPL Docs\HPL Docs\Inputs\TenderDocumentTS1471.pdf"
    params_path = r"C:\Users\Pawan Pandey\Documents\HPL_development_work\hpl_dev\parameter.json"
    output_path = r"C:\Users\Pawan Pandey\Documents\HPL_development_work\hpl_dev\parameter_3chunks.xlsx"

    run_pipeline(pdf_path, params_path, output_path)
