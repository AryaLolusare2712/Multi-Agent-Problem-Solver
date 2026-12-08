"""Review final answers and revise until the critic accepts them."""

import json


def parse_review(text):
    """Parse a strict critic verdict; uncertain or malformed output requires revision."""
    text = text.strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        verdict = str(data.get("verdict", "")).strip().lower()
        feedback = data.get("feedback")
        changes_needed = data.get("changes_needed")
        if not isinstance(changes_needed, bool):
            raise ValueError("Invalid changes_needed")
        if verdict not in {"positive", "neutral", "negative"} or not isinstance(feedback, str) or not feedback.strip():
            raise ValueError("Invalid verdict or feedback")
        return ("negative" if changes_needed else verdict), feedback.strip()
    except (ValueError, TypeError):
        return "negative", "The critic response was unclear. Reassess the solution and provide a precise review."


def review_solution(model, problem, solution, max_reviews=4, on_update=None):
    """Return the last solution, review history and whether the critic accepted it."""
    history = []
    for round_number in range(1, max_reviews + 1):
        review_prompt = (
            "Review the proposed answer against the original problem. Respond only with a JSON object "
            'containing "verdict" ("positive", "neutral", or "negative"), "changes_needed" (boolean), and "feedback" (a nonempty string). '
            "Use negative whenever any correction or change is needed; positive or neutral only when no change is needed.\n\n"
            f"PROBLEM:\n{problem}\n\nPROPOSED ANSWER:\n{solution}"
        )
        verdict, feedback = parse_review(model.generate_content(review_prompt).text)
        history.append((round_number, verdict, feedback))
        if on_update:
            on_update(round_number, verdict, feedback)
        if verdict in {"positive", "neutral"}:
            return solution, history, True
        if round_number == max_reviews:
            break
        revised = model.generate_content(
            "Revise the answer to address every item of critic feedback. Return the complete updated answer.\n\n"
            f"PROBLEM:\n{problem}\n\nCURRENT ANSWER:\n{solution}\n\nCRITIC FEEDBACK:\n{feedback}"
        ).text
        if not revised or not revised.strip():
            raise ValueError("The model returned an empty revision")
        solution = revised
    return solution, history, False
