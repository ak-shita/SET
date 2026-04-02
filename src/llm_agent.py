import google.generativeai as genai


def get_llm_reasoning(api_key, paper_contents, structural_gaps):
    if not api_key:
        return "API Key missing. Please check your .env file."

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.5-flash')

    context = "\n\n".join([
        f"Paper {i+1}: {txt[:2500]}"
        for i, txt in enumerate(paper_contents)
    ])

    prompt = f"""
    You are a Senior Research Scientist.

    CONTEXT:
    {context}

    STRUCTURAL GAPS:
    {structural_gaps}

    TASK:
    Identify 3 high-impact research gaps.

    FORMAT STRICTLY:

    GAP_TITLE: [Title]

    REASONING: [Why missing]

    RESEARCH_QUESTION: [Clear research question]

    HYPOTHESIS: [Testable hypothesis]

    EVIDENCE_QUOTE: "[Quote]"

    DIRECTION: [Next step]

    ---
    """

    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Reasoning Error: {str(e)}"