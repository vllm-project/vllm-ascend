# Sonnet sampling follows vLLM 3313825983, benchmarks/datasets/datasets.py (Apache-2.0).
import hashlib
import json
import random
from pathlib import Path

SOURCE = Path(__file__).with_name("sonnet.txt")
COUNT, LIMIT, OUTPUT, SEED = 200, 128, 100, 1


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(tokenizer):
    # Keep the old completions backend's rendered prompt, with zero shared poem lines.
    lines = SOURCE.read_text(encoding="utf8").splitlines(keepends=True)
    rng = random.Random(SEED)
    base = "Pick as many lines as you can from these poem lines:\n"

    def render(text):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            tokenize=False,
        )

    def size(text):
        return len(tokenizer(text).input_ids)

    avg = sum(map(size, lines)) / len(lines)
    offset = size(render(base))
    if offset >= LIMIT or avg <= 0:
        raise ValueError(f"Invalid template or tokenizer: offset={offset}, line mean={avg}")
    n = max(round((LIMIT - offset) / avg), 1)
    rows, lengths = [], []
    for _ in range(COUNT * 100):
        prompt = render(base + "".join(rng.choices(lines, k=n)))
        length = size(prompt)
        if length <= LIMIT:
            rows.append({"prompt": prompt, "output_tokens": OUTPUT})
            lengths.append(length)
            if len(rows) == COUNT:
                return rows, lengths
    raise RuntimeError("Cannot sample enough prompts <=128 tokens. Check tokenizer/template.")


def prepare(folder, model):
    from vllm.tokenizers import get_tokenizer

    tokenizer = get_tokenizer(model, tokenizer_mode="auto", trust_remote_code=True)
    rows, lengths = sample(tokenizer)
    path = folder / "requests.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    meta = {
        "model": model,
        "tokenizer": type(tokenizer).__name__,
        "seed": SEED,
        "count": COUNT,
        "input_limit": LIMIT,
        "prefix": 0,
        "output": OUTPUT,
        "input_lengths": lengths,
        "source_sha256": digest(SOURCE),
        "sha256": digest(path),
    }
    (folder / "dataset.json").write_text(json.dumps(meta, indent=2))
    print(f"{path}  input tokens min/avg/max = {min(lengths)}/{sum(lengths) / COUNT:.2f}/{max(lengths)}")


if __name__ == "__main__":
    import sys

    prepare(Path(sys.argv[1]), sys.argv[2])

