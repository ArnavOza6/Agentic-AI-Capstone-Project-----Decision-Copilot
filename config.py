"""
config.py
API keys imported from a .env file which is never committed to github to prevent api keys going public.
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Loads variables from a local .env file into os.environ.
load_dotenv()

if "GROQ_API_KEY" not in os.environ:
    raise RuntimeError(
        "GROQ_API_KEY not set. Copy .env.example to .env and add your "
        "real key (get one free at https://console.groq.com/keys)."
    )

# llama-3.3-70b-versatile: reliable free tool - calling.
DEFAULT_MODEL = "llama-3.3-70b-versatile"


def get_llm(temperature: float = 0):
    """Low temp (default 0) = moredeterministic reasoning, which matters most for Supervisor and Critic."""
    return ChatGroq(
        model=DEFAULT_MODEL,
        temperature=temperature,
    )