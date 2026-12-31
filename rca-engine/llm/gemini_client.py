
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)



class GeminiClient:

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env")

        self.client = genai.Client(api_key=api_key)

        self.model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

    def generate_explanation(self, prompt: str) -> str:

        response = self.client.interactions.create(
            model=self.model,
            input=prompt,
            timeout=20
        )

        if not response.output_text:
            raise RuntimeError("Gemini returned an empty response.")

        return response.output_text
