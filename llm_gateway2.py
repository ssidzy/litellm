import os
import yaml
import threading
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
import litellm
from litellm import Router

# Load environment secrets (.env)
load_dotenv()

# Load YAML config (config.yaml)
def load_config():
    with open("src/config2.yaml", "r") as f:
        return yaml.safe_load(f)

config = load_config()

# Initialize FastAPI
app = FastAPI(title="LLM Gateway", version="1.0")

# Build Router directly from config
def build_router():
    """Build router directly from config.yaml model_list"""
    router = Router(
        model_list=config["model_list"],
        debug_level="INFO"
    )
    return router

# Create router
router = build_router()

# OpenAI-compatible request format
class OpenAIRequest(BaseModel):
    model: str
    messages: list
    temperature: float = 0.7
    max_tokens: int = None
    stream: bool = False

@app.post("/v1/chat/completions")
def openai_compatible_endpoint(request: OpenAIRequest):
    """OpenAI-compatible endpoint"""
    try:
        response = router.completion(
            model=request.model,
            messages=request.messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=request.stream
        )
        
        if request.stream:
            # Handle streaming response
            def generate():
                for chunk in response:
                    yield f"data: {chunk}\n\n"
            return StreamingResponse(generate(), media_type="text/event-stream")
        else:
            return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

# List available models
@app.get("/models")
def list_models():
    return [{"id": m["model_name"], "object": "model"} for m in config["model_list"]]

# Hot Reload
@app.post("/reload")
def reload_models():
    global config, router
    config = load_config()
    router = build_router()
    return {"status": "reloaded", "models": list_models()}

# Run FastAPI
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)