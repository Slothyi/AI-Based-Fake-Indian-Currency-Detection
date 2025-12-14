import os
import io
import base64
from google import genai
from google.genai import types
from google.genai.errors import APIError
from PIL import Image
from dotenv import load_dotenv

def test_gemini_api():
    """Test Google Gemini API connectivity and multimodal capability using the SDK."""
    
    # --- 1. Set up API Key ---
    # It is highly recommended to set the API key as an environment variable
    # named GEMINI_API_KEY. The SDK client will automatically pick it up.
    # If not set, you can pass it directly: client = genai.Client(api_key="YOUR_API_KEY")
    load_dotenv()
    
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        # NOTE: Using a placeholder key here will fail the API call.
        # Replace "sk-31683c64902548de97ef2896046482aa" with your actual key
        # or set the environment variable.
        print("⚠️ GEMINI_API_KEY environment variable not found.")
        print("Attempting to use hardcoded key for demonstration...")
        api_key = "YOUR_GEMINI_API_KEY_HERE" # Replace this with your actual key if needed for testing
    
    try:
        # Initialize the client. It will use the environment variable if available.
        client = genai.Client(api_key=api_key) 
    except Exception as e:
        print(f"❌ Failed to initialize Gemini Client: {e}")
        return

    # --- 2. Create a simple test image (White square) ---
    img = Image.new('RGB', (100, 50), color='white')
    # The SDK can directly accept the PIL Image object, simplifying the process.
    
    # --- 3. Define the Multimodal Content ---
    # The contents list defines the sequence of parts (text and image).
    contents = [
        "What do you see in this image? Respond with a single short sentence.",
        img  # Pass the PIL Image object directly to the contents list
    ]
    
    # --- 4. Make the API Call ---
    model_name = "gemini-2.5-flash" 
    print(f"Testing Gemini API with model: {model_name}...")
    
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                max_output_tokens=50 # Set max tokens for a concise response
            )
        )
        
        print("\n--- API Call Successful ---")
        print(f"Model Used: {model_name}")
        print(f"Generated Text: {response.text.strip()}")
        print("✅ API is working!")

    except APIError as e:
        print("\n--- API Call Failed ---")
        print(f"❌ Gemini API Error: {e}")
        print("Check your API key, model name, and rate limits.")
    except Exception as e:
        print(f"\n❌ An unexpected error occurred: {e}")

if __name__ == "__main__":
    test_gemini_api()