"""Shared definitions for query-type annotation and classification."""

QUERY_TYPES = {
    "information_explanation": "Requests facts, definitions, or explanations.",
    "procedural_instruction": "Requests steps or directions for doing something.",
    "code_technical": "Requests code, debugging, or technical troubleshooting.",
    "create_transform": "Requests creating, editing, translating, summarizing, or transforming content.",
    "advice_planning": "Requests advice, a recommendation, or a plan.",
    "roleplay_simulation": "Requests acting as a character or simulating a scenario.",
    "evaluation_analysis": "Requests analyzing, comparing, classifying, or judging material.",
    "problem_solving": "Requests a solution to a math, logic, or similar problem.",
    "other_task": "A clear task that does not fit the other categories.",
    "unclear": "The request is too ambiguous or incomplete to classify.",
}
