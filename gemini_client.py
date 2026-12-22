"""Google Gemini client with clear errors and retries for temporary failures."""
import time
from functools import lru_cache

import config

RETRY_CODES = {408, 429, 500, 502, 503, 504}


class LLMError(Exception):
    """Gemini could not produce an answer. The message is safe to show to the user."""


@lru_cache(maxsize=1)
def get_client():
    key = config.gemini_api_key()
    if not key:
        raise LLMError(
            "No Gemini API key found. Create a .env file containing GEMINI_API_KEY=your_key "
            "(get one at https://aistudio.google.com/apikey)."
        )
    from google import genai

    return genai.Client(api_key=key)


def generate(prompt: str, retries: int = 3, client=None) -> str:
    """Send a prompt to Gemini and return the answer text."""
    from google.genai import errors

    client = client or get_client()
    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(model=config.GEMINI_MODEL, contents=prompt)
        except errors.APIError as error:
            if error.code in RETRY_CODES and attempt < retries:
                time.sleep(2**attempt)
                continue
            if error.code in (400, 401, 403) and "key" in str(error.message).lower():
                raise LLMError("The Gemini API key is not valid. Check GEMINI_API_KEY in .env.") from error
            if error.code == 404:
                raise LLMError(
                    f"Gemini model '{config.GEMINI_MODEL}' was not found. Set GEMINI_MODEL in .env."
                ) from error
            if error.code == 429:
                raise LLMError("Gemini rate limit or quota reached. Wait a minute and try again.") from error
            raise LLMError(f"Gemini API error {error.code}: {error.message}") from error
        except Exception as error:  # network problems, timeouts
            if attempt < retries:
                time.sleep(2**attempt)
                continue
            raise LLMError(f"Could not reach Gemini: {error}") from error

        text = (response.text or "").strip()
        if not text:
            raise LLMError("Gemini returned no answer (it may have been blocked by safety filters).")
        return text
    raise LLMError("Gemini did not answer after several attempts.")
