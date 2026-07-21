import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

raw_endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
# Extrait 'https://testmodelesprit.services.ai.azure.com' de l'url complète
azure_base_endpoint = raw_endpoint.split("/openai")[0]

model = init_chat_model(
    model=os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
    model_provider="azure_openai",
    azure_endpoint=azure_base_endpoint,
    api_key=os.environ["OPENAI_API_KEY"],
    azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
    api_version="2024-02-15-preview",  # Version d'API courante et stable pour Azure OpenAI
    temperature=0.7,
    timeout=30,
    max_tokens=1000,
    max_retries=6,  
)