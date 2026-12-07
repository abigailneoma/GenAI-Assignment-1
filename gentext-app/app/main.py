from pathlib import Path

import spacy
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel

from app.bigram_model import BigramModel
from app.cnn_model import WEIGHTS_PATH, load_model, predict
from app.llm_model import load_llm
from helper_lib import rl_format
from helper_lib.generator import generate_diffusion_png, generate_energy_png, generate_png
from helper_lib.model import DiffusionModel, EnergyModel, Generator
from helper_lib.utils import load_model as load_weights

app = FastAPI()

# Medium English model ships with 300-dimensional word vectors (Module 2)
nlp = spacy.load("en_core_web_md")

# Sample corpus for the bigram model
corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. "
    "It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective",
]

bigram_model = BigramModel(corpus)

# CIFAR10 CNN classifier (Assignment 2); weights come from the training notebook
cnn = load_model() if WEIGHTS_PATH.exists() else None

# MNIST GAN generator (Assignment 3); weights come from the training notebook
GAN_WEIGHTS_PATH = Path(__file__).parent / "gan_mnist.pt"
gan_generator = load_weights(Generator(), GAN_WEIGHTS_PATH) if GAN_WEIGHTS_PATH.exists() else None

# CIFAR10 energy-based and diffusion models (Assignment 4); weights come from scripts/train_generative.py
ENERGY_WEIGHTS_PATH = Path(__file__).parent / "energy_cifar10.pt"
energy_model = load_weights(EnergyModel(), ENERGY_WEIGHTS_PATH) if ENERGY_WEIGHTS_PATH.exists() else None
DIFFUSION_WEIGHTS_PATH = Path(__file__).parent / "diffusion_cifar10.pt"
diffusion_model = load_weights(DiffusionModel(), DIFFUSION_WEIGHTS_PATH) if DIFFUSION_WEIGHTS_PATH.exists() else None

# Module 8 GPT with RL format post-training (REINFORCE, Module 11); weights come from scripts/train_rl_format.py
llm_model, llm_vocab = load_llm()


class TextGenerationRequest(BaseModel):
    start_word: str
    length: int


class EmbeddingRequest(BaseModel):
    word: str


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(request.start_word, request.length)
    return {"generated_text": generated_text}


@app.post("/generate_with_llm")
def generate_with_llm(request: TextGenerationRequest):
    """Answer `start_word` (the question) in the learned format, using at most `length` words."""
    if llm_model is None:
        raise HTTPException(status_code=503, detail="LLM weights not found. Run: uv run python -m scripts.train_rl_format")
    try:
        words = rl_format.answer(llm_model, llm_vocab, request.start_word, max_words=request.length)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"generated_text": " ".join(words)}


@app.post("/embedding")
def calculate_embedding(request: EmbeddingRequest):
    vector = nlp(request.word).vector
    return {"word": request.word, "dimensions": len(vector), "embedding": vector.tolist()}


@app.post("/classify")
async def classify_image(file: UploadFile = File(...)):
    if cnn is None:
        raise HTTPException(status_code=503, detail="Model weights not found")
    try:
        return predict(cnn, await file.read())
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image")


@app.get("/generate-digits")
def generate_digits(num_samples: int = Query(10, ge=1, le=64)):
    if gan_generator is None:
        raise HTTPException(status_code=503, detail="GAN weights not found")
    return Response(content=generate_png(gan_generator, num_samples), media_type="image/png")


@app.get("/generate-energy")
def generate_energy(num_samples: int = Query(5, ge=1, le=16), steps: int = Query(200, ge=1, le=1000)):
    if energy_model is None:
        raise HTTPException(status_code=503, detail="Energy model weights not found")
    return Response(content=generate_energy_png(energy_model, num_samples, steps=steps), media_type="image/png")


@app.get("/generate-diffusion")
def generate_diffusion(num_samples: int = Query(5, ge=1, le=16)):
    if diffusion_model is None:
        raise HTTPException(status_code=503, detail="Diffusion model weights not found")
    return Response(content=generate_diffusion_png(diffusion_model, num_samples), media_type="image/png")
