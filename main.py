import pickle

from fastapi import FastAPI, staticfiles
import re
from pydentic import BaseModel, Field
from keras.model import load_model
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()


"""
1. We are going to make some constants like:
A. Model Path (BiGRU)
B. Tokenizer Path
C. Max Sequence Length
D. Emotion Labels
E. Emotion emojis
"""
model_path = "Artifacts/BiGRU_model.keras"
tokenizer_path = "Artifacts/tokenizer.pkl"
max_sequence_length = 10000
emotion_label = ["sadness", "joy", "love", "anger", "fear", "surprise"]

EMOTION_EMOJIS = {
    "sadness": "😢",
    "joy": "😄",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲",
}


# 2 Prepprocess the text

def preprocess_text(text: str)->str:
    text = text.lower()
    text = re.sub(r"'","",text)
    text = re.sub(r"[^a-z0-9\s]"," ", text)
    text = re.sub(r"\s+", " ",text).strip()
    return text



# 3 Request and Response Schema

class TextInput(BaseModel):
    text : str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The sentence to analyze",
        json_schema_extra={"example": "I feel so happy and excited"}
        )


class PredictionResponse(BaseModel):
    text: str
    predicted_emotion: str
    confidence : float
    all_probabilites: dict[str, float]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


#4 Model Loading and lifeSpan Mangaement

dl_model = {}

async def lifespan(app:FastAPI):
    print('loading the model and tokenizer')
    dl_model['BiGRU'] = Load_model(model_path)
    with open(tokenizer_path, "rb") as file:
        dl_model['tokenizer'] = pickle.load(file)

    print("Model and tokenizer loaded successfully")

    yield
    dl_model.clear()


# 5 Mount the static files to fast api app

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.mount('/static', StaticFiles(directory='static'), name='static')




# 6 API Endpoints