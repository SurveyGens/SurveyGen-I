import json
import re
import openai
import os
import asyncio
from openai import AsyncOpenAI, OpenAI
import os

import subprocess
import json


class OllamaLlmService:
    def __init__(self, model: str = "gemma3:12b"):
        self.model = model

    def ask(self, prompt: str, mode: str = "default") -> str:
        """
        Sends a prompt to the local Ollama model via subprocess.
        Returns the raw output text from the model.
        """
        system_instruction = (
            "You are a helpful assistant. "
            "Your job is to return ONLY a valid JSON object, "
            "with no explanation or additional commentary. "
            "Do not write anything before or after the JSON. "
            "If uncertain, return the JSON anyway using your best guess."
            "\n\n"
        )
        prompt = system_instruction + prompt
        try:
            result = subprocess.run(
                ["ollama", "run", self.model],
                input=prompt.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=120
            )
            return result.stdout.decode("utf-8")
        except subprocess.TimeoutExpired:
            return "ERROR: Request timed out"
        except Exception as e:
            return f"ERROR: {str(e)}"
        
class LlmServiceAsync:
    def __init__(self, api_key,model: str = "gpt-4o-mini-2024-07-18"):
        self.api_key = api_key
        self.client = AsyncOpenAI(api_key=self.api_key)

        #self.client = openai.OpenAI(base_url=endpoint,api_key=api_key)
        self.model = model


    async def ask(self, prompt: str, mode: str = "default"):

        if mode == "keywords":
            system_prompt = "You are a thoughtful, expert scientist, and you are knowledgeable about carefully crafting a search phrase to find useful papers in a search engine."
            temperature = 0
        else:
            system_prompt = "You are an academic assistant."
            temperature = 0

        response = await self.client.responses.create(
            model=self.model,
            instructions=system_prompt,
            temperature=temperature,
            input=prompt
        )
        return response

class LlmService:
    def __init__(self, api_key,model: str = "gpt-4o-mini-2024-07-18"):
        self.api_key = api_key
        self.client = OpenAI(api_key=self.api_key)

        #self.client = openai.OpenAI(base_url=endpoint,api_key=api_key)
        self.model = model

    # def ask(self, prompt: str, mode: str = "default"):

    #     if mode == "keywords":
    #         system_prompt = "You are a thoughtful, expert scientist, and you are knowledgeable about carefully crafting a search phrase to find useful papers in a search engine."
    #         temperature = 0
    #     else:
    #         system_prompt = "You are an academic assistant."
    #         temperature = 0

    #     response = self.client.responses.create(
    #         model=self.model,
    #         instructions=system_prompt,
    #         temperature=temperature,
    #         input=prompt
    #     )
    #     #print(response.output_text)
    #     return response
    def ask(self, prompt: str, mode: str = "default"):
        if mode == "keywords":
            system_prompt = "You are a thoughtful, expert scientist..."
        else:
            system_prompt = "You are an academic assistant."

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        # 
        return response.choices[0].message.content.strip()




#llm_service = LlmService()
#asyncio.run(llm_service.ask(prompt="Explain disestablishmentarianism to a smart five year old."))
