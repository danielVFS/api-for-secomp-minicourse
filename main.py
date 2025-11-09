import os
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware

from dotenv import load_dotenv
load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

if not OPENROUTER_API_KEY:
    print("!!! ALERTA: Variável de ambiente OPENROUTER_API_KEY não encontrada.")


class ChatRequest(BaseModel):
    prompt: str
    model_name: Optional[str] = "openai/gpt-4o-mini"
    temperature: Optional[float] = 0.0
    max_tokens: Optional[int] = 2048

class ChatResponse(BaseModel):
    response: str

app = FastAPI(
    title="API Proxy para Minicurso",
    description="Um proxy simples para proteger a chave da API do OpenRouter."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],  
    allow_headers=["*"], 
)

@app.get("/")
def read_root():
    return {"status": "API está funcionando!"}


@app.post("/completions", response_model=ChatResponse)
def create_completion(request_data: ChatRequest):
    """
    Recebe um prompt e retorna a conclusão do modelo de linguagem.
    """
    if not OPENROUTER_API_KEY:
        raise HTTPException(
            status_code=500, 
            detail="Erro de configuração no servidor: Chave da API não encontrada."
        )

    try:
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": request_data.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": "Você é um assistente especializado em extrair informações estruturadas de documentos textuais."
                },
                {"role": "user", "content": request_data.prompt}
            ],
            "temperature": request_data.temperature,
            "max_tokens": request_data.max_tokens
        }

        response = requests.post(BASE_URL, headers=headers, json=payload)
        
        response.raise_for_status() 
        
        data = response.json()
        content = data["choices"][0]["message"]["content"].strip()
        
        return ChatResponse(response=content)

    except requests.exceptions.HTTPError as http_err:
        print(f"Erro HTTP: {http_err} - {response.text}")
        raise HTTPException(
            status_code=response.status_code, 
            detail=f"Erro na API externa: {response.text}"
        )
    except Exception as e:
        print(f"Ocorreu um erro: {e}")
        raise HTTPException(
            status_code=500, 
            detail=f"Erro interno do servidor: {str(e)}"
        )