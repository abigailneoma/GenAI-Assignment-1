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

## Fine-tuned LLM with RL post-training (`/generate_with_llm`)

GPT-2 (`openai-community/gpt2`) is fine-tuned on question answering with the Nectar dataset
(Module 9), then post-trained with reinforcement learning to answer in a fixed format:

- starts with **"That is a great question"**
- ends with **"let me know if you have any other questions"**

Code: `helper_lib/llm.py` (data loaders, SFT loop, RL loop, reward) and `scripts/train_llm.py`.

```bash
uv run python -m scripts.train_llm      # SFT (1 epoch) then RL (60 steps); writes app/llm_rl/
curl -X POST http://127.0.0.1:8000/generate_with_llm -H "Content-Type: application/json" \
  -d '{"start_word": "What is the capital of France?", "length": 40}'
```

`start_word` is used as the question and `length` as the word budget (budgets under ~20 words are
too short to finish the format). Weights are not committed; run the training script to create them.

**RL method.** GRPO-style policy gradient: sample 8 answers for each of 4 questions per step, score each
with a format reward, use the within-group normalised reward as the advantage, and add a KL penalty
to the SFT model. Two details matter:

- *Cold start.* Plain GPT-2 never produces the format, so every reward would be 0 and RL would get no
  gradient. 8% of the SFT answers are wrapped in the format so RL has something to amplify.
- *Reward hacking.* Rewarding only the two phrases made the policy collapse to
  "That is a great question! Let me know if you have any other questions." with no answer. The reward
  now penalises a body shorter than 8 words.

Results on 48 held-out questions are saved in `rl_results.json` (`before` = after SFT, `after` = after RL).
Known limitation: the policy can still pad the body by repeating the closing phrase.
