
from gemini_client import GeminiClient


def main():
    try:
        gemini = GeminiClient()

        prompt = """
        You are an AI assistant helping analyse microservice failures.

        Explain in simple terms:
        What is root cause analysis in a microservice architecture?

        Give one practical example involving an Order service
        and a Payment service.
        """

        print("Sending request to Gemini...")

        explanation = gemini.generate_explanation(prompt)

        print("\n===== GEMINI RESPONSE =====")
        print(explanation)

    except Exception as error:
        print("\nGemini API test failed:")
        print(type(error).__name__, error)


if __name__ == "__main__":
    main()
