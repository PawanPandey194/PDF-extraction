"""
pdf_to_excel_rfp_3chunks.py
---------------------------
Optimized for OpenAI GPT-5-mini:
- Splits PDF text into more chunks (20) based on token counts for safety
- Dynamically sets max_completion_tokens based on prompt tokens
- Uses streaming for reliable large responses
- Increased retries and improved continuation logic
- Handles truncated/incomplete JSON better
"""

import os
import json
import math
from dotenv import load_dotenv
from openai import AzureOpenAI
import pandas as pd
from tqdm import tqdm
from typing import List, Dict, Any
import tiktoken  # NEW: For token counting
import time  # NEW: For backoff in retries
# from pdf_data_extractor import ContextAwarePDFExtractor
from pdf_extractor_1 import extract_pdf_content  # Assuming this is your custom module
from docx import Document
# -------------------------------
# CONFIGURATION
# -------------------------------
load_dotenv()

CHUNK_COUNT = 20                # Increased for smaller chunks (~50 pages each)
MODEL = "gpt-5-mini"            # Explicit model name
CONTEXT_WINDOW = 50000        # GPT-5 mini's context (1M tokens)
MAX_COMPLETION_TOKENS_BASE = 10000  # Higher base; adjust dynamically
MAX_RETRIES = 30                 # Increased for more continuation attempts
BUFFER_TOKENS = 2000            # Safety buffer for context

PROMPT_SYSTEM = (
    "You are an expert tender and contract analyst. "
    "You will receive part of an RFP document. "
    "Extract all required parameters as structured JSON. "
    "Return only valid JSON and nothing else. Do not include commentary."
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
   - Each **value** is a list of all relevant and extracted information from the document for that parameter.
   - If multiple clauses or occurrences are found for the same parameter, **include all of them** in the list.

3. **Output Example:**
{
  "Eligibility Criteria": [
    "Clause 1.2.1 - The bidder must have a minimum annual turnover of INR 10 crores in each of the last three financial years.",
    "Clause 2.1.4 - Joint ventures are allowed provided each partner meets 50% of the technical experience criteria."
  ]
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
    api_key = os.getenv("AZURE_OPENAI_KEY")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_version = os.getenv("AZURE_OPENAI_VERSION", "2024-05-01-preview")
    deployment = os.getenv("AZURE_DEPLOYMENT")

    if not api_key or not endpoint:
        raise EnvironmentError(
            "Missing Azure OpenAI credentials. Ensure AZURE_OPENAI_KEY and AZURE_OPENAI_ENDPOINT are set."
        )

    client = AzureOpenAI(api_key=api_key, azure_endpoint=endpoint, api_version=api_version)
    return client, deployment

# -------------------------------
# TOKEN COUNTING (NEW)
# -------------------------------
def count_tokens(text: str, model: str = MODEL) -> int:
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(text))

# -------------------------------
# CHUNK SPLITTING (UPDATED: Token-aware)
# -------------------------------
def split_into_large_chunks(text: str, chunk_count: int = CHUNK_COUNT) -> List[str]:
    # First split by char for rough chunks, then refine by tokens
    n = len(text)
    print(count_tokens(text),"count_tokens")
    chunk_size_char = math.ceil(n / chunk_count)
    rough_chunks = [text[i:i + chunk_size_char] for i in range(0, n, chunk_size_char)]
    
    # Refine: Merge/split if any chunk > 0.8 * (CONTEXT_WINDOW - BUFFER_TOKENS)
    final_chunks = []
    current_chunk = ""
    for rough in rough_chunks:
        if count_tokens(current_chunk + rough) < (CONTEXT_WINDOW - BUFFER_TOKENS) * 0.8:
            print(count_tokens(current_chunk + rough),"count_tokens")
            current_chunk += rough
        else:
            if current_chunk:
                final_chunks.append(current_chunk)
            current_chunk = rough
    if current_chunk:
        final_chunks.append(current_chunk)
    return final_chunks

# -------------------------------
# PROMPT CREATION
# -------------------------------
def build_prompt(chunk_text: str, parameters: List[str]) -> str:
    param_list_text = "\n".join(f"- {p}" for p in parameters)
    return (
        PROMPT_INSTRUCTIONS_TEMPLATE + "\n\n" +
        "Parameters to extract:\n" + param_list_text + "\n\n" +
        "RFP/Tender Document Text:\n" + chunk_text + "\n\nReturn valid JSON now."
    )

# -------------------------------
# LLM CALL WITH STREAMING & AUTO-CONTINUE (UPDATED)
# -------------------------------
def call_llm_for_chunk(client: AzureOpenAI, deployment: str, prompt: str) -> Dict[str, Any]:

    """
    Generate a complete response from the OpenAI Chat API, continuing automatically
    if the output stops due to token limits.

    Args:
        system_prompt (str): The system prompt to set the AI's behavior.
        user_prompt (str): The user's prompt.
        user_data (str): Additional data to include in the user prompt.
        model (str): The OpenAI model to use (default: "gpt-4-turbo").
        max_tokens (int): Maximum tokens per API call (default: 1000).
        max_retries (int): Maximum number of retries for continuation (default: 5).

    Returns:
        str: The complete accumulated response from the AI.

    Raises:
        OpenAIError: If the API call fails due to network issues, rate limits, or invalid inputs.
    """

    system_msg = {"role": "system", "content": PROMPT_SYSTEM}
    user_msg = {"role": "user", "content": prompt}
    messages = [system_msg, user_msg]
    
    prompt_tokens = count_tokens(PROMPT_SYSTEM + prompt)  # Log token count
    max_completion_tokens = min(MAX_COMPLETION_TOKENS_BASE, CONTEXT_WINDOW - prompt_tokens - BUFFER_TOKENS)
    print(f"Prompt tokens: {prompt_tokens} | Setting max_completion_tokens: {max_completion_tokens}")
    
    full_content = ""
    retries = 0

    while retries < MAX_RETRIES:
        try:
            stream = client.chat.completions.create(
                model=deployment if deployment else MODEL,
                messages=messages,
                max_completion_tokens=max_completion_tokens,
                # top_p=1.0,
                # temperature = 0.0,
                # frequency_penalty = 0.0,
                # presence_penalty = 0.0,
                  # Use dynamic max
                # temperature=0.0,  # NEW: Deterministic
                stream=True  # NEW: Streaming for partial captures
            )
            
            print(stream)
            chunk_content = ""
            finish_reason = None
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    chunk_content += chunk.choices[0].delta.content
                if chunk.choices and chunk.choices[0].finish_reason:
                    finish_reason = chunk.choices[0].finish_reason
                    print(f"Chunk finish reason: {finish_reason}")
                    # print(chunk.choices[0].delta.content, end='', flush=True)  # Real-time print for debug
                # retries += 1
                # print(retries,"retries")
            full_content += chunk_content
            # print(f"\nChunk response length: {len(chunk_content)} | Retries: {retries}\n")
            
            # Save partial to file
            with open("llm_partial_responses.txt", "a", encoding="utf-8") as f:
                f.write(full_content + "\n" + "="*60 + "\n")
            # checking truncation issue
            # finish_reason = stream['choices'][0]['finish_reason']
            # Check if likely truncated (e.g., no closing brace or large size)
            # if not full_content.strip().endswith("}") or len(chunk_content) >= max_completion_tokens - 10:
            if finish_reason == "length":
                print("⚠️ Response likely truncated — requesting continuation...")
                messages.append({"role": "assistant", "content": chunk_content})
                messages.append({
                    "role": "user",
                    "content": "Continue the previous JSON response exactly from where it was truncated. "
                               "Start with the next character to ensure the entire output is valid JSON. "
                               "Do not repeat or add extra content."
                })
                retries += 1
                # print(retries,"retries")
                continue
            print(f"Exiting loop, retries: {retries}")
            break  # Exit loop if not truncated
                
        except APIError as e:
            print(f"APIError: {str(e)}")
            if "rate limit" in str(e).lower():
                print("Rate limit hit. Retrying in 80 seconds...")
                time.sleep(80)
                retries += 1
                continue
            full_content += f"\n\n[Error: API call failed - {str(e)}]"
            break
        except Exception as e:
            print(f"Unexpected error: {str(e)}")
            full_content += f"\n\n[Unexpected error: {str(e)}]"
            break
    else:
        # If loop ends without break, it means retries were exhausted
        full_content += "\n\n[Note: Output truncated due to repeated length limit.]"

    # Clean up (remove code fences if present)
    full_content = full_content.strip().lstrip("`").rstrip("`").replace("json", "").strip()

    # Safe JSON parsing with partial salvage
    try:
        parsed = json.loads(full_content)
    except json.JSONDecodeError as e:
        print(f"JSON parse error: {e}")
        # Attempt to fix truncated JSON (e.g., add closing braces)
        if "Expecting" in str(e):
            full_content += '"}' if 'object' in str(e) else ']' if 'array' in str(e) else ''
        try:
            start, end = full_content.find("{"), full_content.rfind("}")
            if start != -1 and end != -1:
                parsed = json.loads(full_content[start:end+1])
            else:
                raise
        except:
            raise ValueError(f"❌ LLM did not return valid JSON:\n{full_content[:500]}")
    return parsed

# -------------------------------
# MERGE RESULTS (unchanged)
# -------------------------------
def merge_chunk_results(results: List[Dict[str, Any]], parameters: List[str]) -> Dict[str, Any]:
    merged = {}
    for param in parameters:
        merged[param] = []
        for chunk in results:
            entry = chunk.get(param)
            if entry:
                if isinstance(entry, list):
                    merged[param].extend(entry)
                else:
                    merged[param].append(entry)
    return merged

# -------------------------------
# SAVE TO EXCEL (unchanged)
# -------------------------------
def save_results_to_excel(result_dict: Dict[str, Any], output_path: str):
    rows = []
    for p, values in result_dict.items():
        rows.append({
            "Parameter": p,
            "Extracted Values": "\n".join(values) if isinstance(values, list) else str(values)
        })
    output_excel = pd.DataFrame(rows)
    output_excel.to_excel(output_path, index=False)
    print(f"✅ Results saved to {output_path}")

    # saving data into the word
    # Step 2: Create a Word document
    doc = Document()
    doc.add_heading('Excel Data Export', level=1)

    # Step 3: Add table to Word
    table = doc.add_table(rows=1, cols=len(output_excel.columns))
    table.style = 'Table Grid'

    # Add header row
    hdr_cells = table.rows[0].cells
    for i, col_name in enumerate(output_excel.columns):
        hdr_cells[i].text = str(col_name)

    # Add data rows
    for _, row in output_excel.iterrows():
        row_cells = table.add_row().cells
        for i, value in enumerate(row):
            row_cells[i].text = str(value)
    
    # Step 4: Save Word file
    output_path = "output.docx"
    doc.save(output_path)

    print(f"✅ Excel data saved into Word document: {output_path}")



# -------------------------------
# MAIN PIPELINE (minor updates for logging)
# -------------------------------
def run_pipeline(pdf_path: str, params_path: str, output_path: str):
    client, deployment = init_azure_client()

    # Load parameters
    with open(params_path, "r", encoding="utf-8") as f:
        parameters = json.load(f)

    # Extract PDF text
    extractor = extract_pdf_content(pdf_path)
    text_with_context = extractor
    # extractor=ContextAwarePDFExtractor(pdf_path)
    # data = extractor.extract_all()
    # text_with_context = data["text_with_context"]
      # Assuming this returns the full text str

    # Split into chunks
    chunks = split_into_large_chunks(text_with_context)
    # print(f"Document split into {len(chunks)} chunks. Total tokens: {count_tokens(text_with_context)}")

    # Process each chunk
    chunk_results = []
    n_ =0
    for i, chunk in enumerate(tqdm(chunks, desc="Processing chunks")):
        # print(f"Chunk {i+1} tokens: {count_tokens(chunk)}")
        n_=n_+1
        print(n_)
        print(i+1,"i")
        prompt = build_prompt(chunk, parameters)
        parsed = call_llm_for_chunk(client, deployment, prompt)
        chunk_results.append(parsed)

        with open(f"output_raw.json{n_}", "w", encoding="utf-8") as f:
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
    output_path = r"C:\Users\Pawan Pandey\Documents\HPL_development_work\hpl_dev\parameter_3chunks_1.xlsx"

    run_pipeline(pdf_path, params_path, output_path)