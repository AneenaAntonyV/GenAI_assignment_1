import os
from pathlib import Path

from groq import Groq
from dotenv import load_dotenv


class GroqModel:

    def __init__(self, config):

        self.config = config
        self.model_name = config["model_name"]

        # Load the API key from the local .env file.
        load_dotenv(
            Path(__file__).resolve().parent / ".env"
        )

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. Check your .env file."
            )

        self.client = Groq(
            api_key=api_key,
            max_retries=5
        )

        print("API provider: Groq")
        print("Selected model:", self.model_name)

    def generate(self, prompt):

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            **self.config["generation"]
        )

        answer = response.choices[0].message.content

        if not answer:
            raise ValueError("The model returned an empty response.")

        return answer.strip()


def create_model(config):

    if config["backend"] == "groq":
        return GroqModel(config)

    raise ValueError("Unsupported model backend.")
