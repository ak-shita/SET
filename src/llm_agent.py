import google.generativeai as genai

def get_llm_reasoning(api_key, paper_contents, structural_gaps):
    if not api_key:
        return "API Key missing. Please check your .env file."

    # Configure the live API
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.5-flash')
    
    context = "\n\n".join([f"Paper {i+1} Snippet: {txt[:2000]}" for i, txt in enumerate(paper_contents)])
    
    prompt = f"""
    You are a Senior Research Scientist. Perform a 'Negative Space Analysis' on these papers.
    
    CONTEXT FROM PAPERS:
    {context}
    
    STRUCTURAL GAPS FOUND:
    {structural_gaps}
    
    TASK:
    Identify 3 non-obvious, high-impact research gaps. Do not just summarize. 
    Look for:
    1. Methodological Voids (Method A from Paper 1 could solve Problem B in Paper 2).
    2. Assumption Conflicts (What are they all ignoring?).
    3. Thematic Silos (What bridge is missing between these clusters?).

    FORMAT:
    ### Gap 1: [Title]
    **Reasoning:** [Why is this missing?]
    **Evidence:** [Which papers suggest this?]
    **Future Direction:** [What should a researcher do next?]
    """
    
    try:
        # Call the live Google API
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Reasoning Error: {str(e)}"