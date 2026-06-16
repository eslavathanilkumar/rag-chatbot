from huggingface_hub import InferenceClient
from dotenv import load_dotenv
import os

load_dotenv()

client = InferenceClient(api_key=os.getenv("HF_TOKEN"))

response = client.text_generation(
    model="google/flan-t5-base",
    prompt="Explain machine learning in simple words",
    max_new_tokens=150
)

print(response)