import google.generativeai as genai

def get_llm_reasoning(api_key, paper_contents, structural_gaps):
    if not api_key:
        return "API Key missing. Please check your .env file."

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.5-flash')
    
    context = "\n\n".join([f"Paper {i+1}: {txt[:2500]}" for i, txt in enumerate(paper_contents)])
    
    prompt = f"""
    You are a Senior Research Scientist. Perform a 'Negative Space Analysis' on these papers.
    
    CONTEXT FROM PAPERS:
    {context}
    
    STRUCTURAL GAPS FOUND:
    {structural_gaps}
    
    TASK:
    Identify 3 non-obvious, high-impact research gaps.
    
    YOU MUST FORMAT YOUR RESPONSE EXACTLY LIKE THIS FOR EACH GAP:
    GAP_TITLE: [The Title]
    REASONING: [Why is this missing?]
    EVIDENCE_QUOTE: "[Extract a direct 1-2 sentence quote from the context that proves this limitation]"
    DIRECTION: [What should a researcher do next?]
    ---
    """
    
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Reasoning Error: {str(e)}"

