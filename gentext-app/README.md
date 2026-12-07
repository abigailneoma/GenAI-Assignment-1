# gentext-app

A FastAPI app that generates text with a bigram model and serves spaCy word embeddings (`en_core_web_md`, 300 dimensions).

## Run with Docker

```bash
docker build -t gentext-app .
docker run -p 8000:8000 gentext-app
```

Then open http://127.0.0.1:8000/docs to try the endpoints, or query them directly:

```bash
curl -X POST http://127.0.0.1:8000/generate -H "Content-Type: application/json" -d '{"start_word": "the", "length": 6}'
curl -X POST http://127.0.0.1:8000/embedding -H "Content-Type: application/json" -d '{"word": "apple"}'
```

## Run locally (without Docker)

```bash
uv sync
uv run fastapi dev app/main.py
```

## Endpoints

| Method | Path          | Body                                   | Returns                                  |
|--------|---------------|----------------------------------------|------------------------------------------|
| GET    | `/`           | none                                   | `{"Hello": "World"}`                     |
| POST   | `/generate`   | `{"start_word": "the", "length": 6}`   | Text generated from bigram probabilities |
| POST   | `/embedding`  | `{"word": "apple"}`                    | The word's 300-dimensional vector        |

## RL post-training of the Module 8 GPT (`/generate_with_llm`)

The word-level GPT from the Module 8 practical (trained on *The Count of Monte Cristo*, 10,000-word vocabulary,
sequence length 30) is post-trained with the REINFORCE algorithm from Module 11 to answer in a fixed format:

- starts with **"that is a great question"**
- ends with **"let me know if you have any other questions"**

(lower-case, no punctuation, as the Module 8 tokenizer sees text.)

| File | What |
|---|---|
| `helper_lib/gpt_model.py` | the Module 8 GPT: cleaning, vocabulary, model, training, save/load |
| `helper_lib/rl_format.py` | RL: `Environment`, `shaped_reward`, `Policy` (REINFORCE), evaluation |
| `scripts/train_rl_format.py` | pre-train (once) then RL; writes `app/models/*.pth` and `rl_results.json` |
| `notebooks/rl_format_gpt.ipynb` | the same experiment as a notebook, with plots |

```bash
uv run python -m scripts.train_rl_format        # ~3 min pre-training (first run) + ~5 min RL on CPU
uv run fastapi run app/main.py
curl -X POST http://127.0.0.1:8000/generate_with_llm -H "Content-Type: application/json" \
  -d '{"start_word": "who is the count of monte", "length": 32}'
```

`start_word` is the question and `length` is the maximum number of words (the format needs about 20; with a
smaller budget the closing phrase is cut off). The RL checkpoint `app/models/gpt_monte_cristo_rl.pth` is committed,
so the endpoint works without training.

**Method.** State = the last 30 words, action = the next word, policy = the GPT. Reward = +1 per opening word in
place, +1 per closing word reached, completion bonuses, then +10 for the full format and -2 otherwise.
Differences from the Module 11 loop:

- *Batched episodes* (same maths, much faster).
- *Every action's log-probability enters the loss.* Module 11's `compute_loss(logp, ...)` receives only the last one.
- *Baseline and KL penalty:* the batch's mean return is subtracted from R(tau), and a KL penalty to the pre-trained model is added to the per-word reward.
- *Exploration hints.* The pre-trained model almost never writes "question" after "that is a great", so REINFORCE stalled at 4 of 5 opening words.
  With a decaying probability a step that is on track takes the next format word, like Module 11's `admissible_idxs`. It reaches 0 during training.
- *No empty answers.* A body of at least 6 different-enough words is required; otherwise the policy learns "opening + closing" with no answer.

Results on held-out questions are in `rl_results.json` and the notebook. The format is learned; the body text is still
Monte Cristo word salad, since the model is tiny and the reward only asks the body to exist.
