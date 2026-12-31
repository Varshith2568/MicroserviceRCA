from .gemini_client import GeminiClient


class RCAExplainer:

    def __init__(self):
        self.gemini = GeminiClient()

    def explain(self, evidence: dict) -> str:

        prompt = f"""
You are a microservice root cause analysis assistant.

Analyze the following evidence and explain the detected failures.

EVIDENCE:
{evidence}

Rules:
1. Use only the supplied evidence.
2. Treat ML predictions as predictions, not confirmed facts.
3. Do not invent metrics, services, or failure events.
4. Explain which services show abnormal behavior.
5. Use downstream request outcomes to explain possible dependencies.
6. Mention uncertainty when evidence is insufficient.
7. Do not override or invent ML predictions.

Provide your response in these sections:
- Detected causes
- Supporting evidence
- Possible failure propagation
- Confidence and limitations
- Recommended investigation steps
"""

        return self.gemini.generate_explanation(prompt)