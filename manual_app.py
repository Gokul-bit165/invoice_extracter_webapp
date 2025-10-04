import streamlit as st
import pandas as pd
import ollama
import json
import io
from typing import List

# --------------------------------------------------------------------------
#  LLM PARSING FUNCTION (The Core Logic)
# --------------------------------------------------------------------------

def extract_structured_data_with_llm(text_lines: List[str]):
    """
    Takes a list of raw text lines and uses a strict prompt with Llama 3
    to extract structured data, preventing data hallucination.
    """
    full_text = "\n".join(text_lines)
    
    # This strict prompt is crucial for getting accurate, non-invented data
    prompt = f"""
    You are an expert data extraction API. Your job is to extract structured information from the provided invoice text.

    **Rules:**
    1.  Follow the JSON schema precisely.
    2.  Extract the information directly from the text.
    3.  **Crucially, if you cannot find a value for any field in the text, you MUST use an empty string `""` or `null`. Do not invent or guess data.**

    **JSON Schema:**
    {{
      "vendor_name": "string",
      "vendor_gstin": "string",
      "invoice_number": "string",
      "invoice_date": "string",
      "customer_name": "string",
      "total_amount": "float",
      "bank_name": "string",
      "account_number": "string",
      "ifsc_code": "string",
      "items": [
        {{
          "description": "string",
          "hsn_code": "string",
          "quantity": "float",
          "rate": "float",
          "amount": "float"
        }}
      ]
    }}

    **Invoice Text to Analyze:**
    ---
    {full_text}
    ---
    Now, provide the extracted data in a single JSON object.
    """
    
    try:
        response = ollama.chat(model="llama3", messages=[{'role': 'user', 'content': prompt}], format="json")
        data = json.loads(response['message']['content'])
        return data
    except Exception as e:
        st.error(f"Failed to parse data with Llama 3. Make sure your Ollama server is running. Error: {e}")
        return None

# --------------------------------------------------------------------------
#  STREAMLIT APP UI
# --------------------------------------------------------------------------

st.set_page_config(layout="wide")
st.title("📄 Invoice Parser: From Raw Text to Structured Data")

st.info("ℹ️ **Instructions:** Run your `extract_raw_text.py` script on an invoice image first. Then, copy the resulting raw text and paste it into the text box below.")

# Input text area for the raw OCR output
raw_text = st.text_area(
    "Paste Raw Invoice Text Here",
    height=300,
    placeholder="NAGANNA RAAJAA SILK INDUSTRIES\n15/4 A, Radio Room Backside...\nGSTIN: 33DCRPK0145Q1Z5\n...",
)

# Button to trigger the extraction process
if st.button("Extract Structured Data"):
    if raw_text:
        text_lines = raw_text.splitlines()
        
        with st.spinner("🤖 Structuring data with Llama 3..."):
            structured_data = extract_structured_data_with_llm(text_lines)

        if structured_data:
            st.success("Data extracted successfully!")
            try:
                # Create DataFrames from the structured data
                summary_data = {k: v for k, v in structured_data.items() if k != 'items'}
                summary_df = pd.DataFrame([summary_data])
                
                items_list = structured_data.get("items", [])
                items_df = pd.DataFrame(items_list) if items_list else pd.DataFrame()

                # Display the results
                st.subheader("✅ Invoice Summary")
                st.dataframe(summary_df)
                st.subheader("🧾 Invoice Items")
                st.dataframe(items_df)

                # --- Create Flattened DataFrame for CSV Export ---
                if not items_df.empty:
                    flat_df = items_df.copy()
                    for col, value in summary_data.items():
                        flat_df[col] = value
                    
                    st.download_button(
                        label="📥 Download as CSV",
                        data=flat_df.to_csv(index=False).encode('utf-8'),
                        file_name="invoice_data.csv",
                        mime="text/csv",
                    )
            except Exception as e:
                st.error(f"Error creating DataFrames from the LLM response: {e}")
                st.json(structured_data) # Display the raw JSON if DataFrame creation fails
    else:
        st.warning("Please paste the raw text from your invoice into the text area.")