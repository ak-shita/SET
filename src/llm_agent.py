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

def generate_framework(api_key, gaps_text):
    if not api_key:
        return "API Key missing. Please check your .env file."

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.5-flash')
    
    prompt = f"""
    You are an expert academic grant writer. 
    I have identified the following research gaps in the current literature:
    {gaps_text}
    
    TASK:
    1. Select the SINGLE most impactful gap from the list provided.
    2. Write a highly professional, structured "Research Framework" (Proposal Outline) dedicated entirely to solving that ONE specific gap. 
    
    Format it exactly with these Markdown headers:
    ## Selected Target Gap: [Name of the gap you chose]
    ## 1. Proposed Project Title
    ## 2. Problem Statement
    ## 3. Core Objectives
    ## 4. Proposed Methodology
    ## 5. Expected Academic Impact
    
    Keep the tone strictly academic and objective. Do not use fluff.
    """
    
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Framework Generation Error: {str(e)}"