import os
import yaml
import subprocess
import threading
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from litellm import Router

# Load environment secrets (.env)
load_dotenv()

# Load YAML config (config.yaml)
def load_config():
    with open("src/config.yaml", "r") as f:
        return yaml.safe_load(f)

config = load_config()

# Initialize FastAPI
app = FastAPI(title="LLM Gateway Wrapper", version="1.0")

LITELLM_PORT = 4000
LITELLM_PROXY_URL = f"http://localhost:{LITELLM_PORT}"

# Start LiteLLM Proxy via subprocess
def start_litellm_proxy():
    print("Starting LiteLLM Proxy on port 4000...")
    subprocess.Popen([
        "litellm",
        "--config", "src/config.yaml",
        "--port", str(LITELLM_PORT),
        "--debug"
    ])

# Start proxy in background
threading.Thread(target=start_litellm_proxy, daemon=True).start()

# OpenAI-compatible request format
class OpenAIRequest(BaseModel):
    model: str
    messages: list
    temperature: float = 0.7
    max_tokens: int = None
    stream: bool = False

# Build Proxy Router
def build_proxy_router():
    """
    Build router that proxies all calls through LiteLLM proxy.
    The proxy handles API keys and enables Langfuse tracing.
    """
    proxy_model_list = []
    
    for entry in config["models"]:
        provider = entry["provider"]
        name = entry["name"]
        
        # Map provider to the format LiteLLM expects when routing
        if provider == "openai":
            model_format = f"openai/{name}"
        elif provider == "azure":
            model_format = f"azure/{name}"
        elif provider == "bedrock":
            model_format = f"bedrock/{name}"
        elif provider == "groq":
            model_format = f"groq/{name}"
        elif provider == "ollama":
            model_format = f"ollama/{name}"
        else:
            model_format = f"{provider}/{name}"
        
        deployment = {
            "model_name": name,
            "litellm_params": {
                "model": model_format,
                "api_base": f"{LITELLM_PROXY_URL}/v1",
                "api_key": "dummy"
            }
        }
        proxy_model_list.append(deployment)
    
    return Router(model_list=proxy_model_list)

# Create proxy router
proxy_router = build_proxy_router()

@app.post("/v1/chat/completions")
def openai_compatible_endpoint(request: OpenAIRequest):
    """
    OpenAI-compatible endpoint for chatOpenAI and other OpenAI clients
    Receives standard OpenAI format and routes through LiteLLM proxy
    Enables langfuse tracing
    """
    loaded_models = [m["model_name"] for m in proxy_router.model_list]
    if request.model not in loaded_models:
        raise HTTPException(status_code=409, detail=f"Model '{request.model}' not found")
    
    try:
        completion = proxy_router.completion(
            model=request.model,
            messages=request.messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            metadata={"endpoint": "/v1/chat/completions"}
        )
        print(completion)
        return completion
    except Exception as e:
        raise HTTPException(status_code=409, detail=f"Error: {str(e)}")

# List available models
@app.get("/models")
def list_models():
    return proxy_router.model_list

# Hot Reload YAML + Router Reload
@app.post("/reload")
def reload_models():
    global config, proxy_router
    config = load_config()
    proxy_router = build_proxy_router()
    return {"status": "reloaded", "models": proxy_router.model_list}

# Run FastAPI
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)