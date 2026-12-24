from fastapi import FastAPI
import re
from pydentic import BaseModel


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

def preprocess_text(text:str)->str:
    text = text.lower()
    text = re.sub(r"'","",text)
    text = re.sub(r"[^a-z0-9\s]"," ",text)
    text = re.sub(r"\s+"," ",text).strip()
    return text



# 3 Request and Response Schema

class TextInput(BaseModel):
    text: str



@app.get("/")
def greet():
    return {"Hello Ayan...."}