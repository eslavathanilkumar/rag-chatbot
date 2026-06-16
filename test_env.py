from dotenv import load_dotenv
import os

load_dotenv()

token = os.getenv("HF_TOKEN")

print("Loaded:", token is not None)

if token:
    print("Starts with hf_:", token.startswith("hf_"))