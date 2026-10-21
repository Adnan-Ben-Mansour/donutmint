import torch
from transformers.modeling_outputs import BaseModelOutput

from src.data.vqa_dataset import VQASample
from src.interp.hyperdonut import HyperDonut


@torch.no_grad()
def collect(
    hdonut: HyperDonut,
    sample: list[VQASample],
    keys: list[str],
    batch_size: int = 8,
) -> dict[str, torch.Tensor]:
    """Activations at the <s_answer> position for every (image, question) pair.

    Returns, for each key, a float16 CPU tensor of shape (n_images, n_questions, d).
    """
    images = [s.image for s in sample]
    questions = [s.question for s in sample]

    donut = hdonut.model
    model = donut.model
    tokenizer = donut.processor.tokenizer
    n_img, n_q = len(images), len(questions)

    hdonut.set_hooks(keys)
    embeddings = torch.cat(
        [
            model.encoder(pixel_values=donut._pixels(images[s : s + batch_size])).last_hidden_state.cpu()
            for s in range(0, n_img, batch_size)
        ]
    )

    activations: dict[str, torch.Tensor] = {}
    for j, prompt in enumerate(donut._prompts(questions)):
        ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
        for s in range(0, n_img, batch_size):
            emb = embeddings[s : s + batch_size].to(model.device)
            model(
                encoder_outputs=BaseModelOutput(last_hidden_state=emb),  # ty: ignore[invalid-argument-type]
                decoder_input_ids=ids.expand(len(emb), -1),
                use_cache=False,
            )
            for key in keys:
                (x,) = hdonut.cache[key]
                x = x[:, :, -1] if key.startswith("CA") and not key.startswith("CAV") else x[:, -1]
                x = x.flatten(1).to("cpu", torch.float16)
                if key not in activations:
                    activations[key] = torch.empty(n_img, n_q, x.shape[1], dtype=torch.float16)
                activations[key][s : s + len(emb), j] = x
                hdonut.cache[key] = []

    hdonut.clear()
    return activations


def decompose(activations: torch.Tensor) -> dict[str, float]:
    """Bimodal functional ANOVA of f(image, question), summarized by mean norms.

    activations: tensor of shape (n_images, n_questions, d).
    """
    f = activations.float()
    f0 = f.mean((0, 1))
    g1 = f.mean(1)
    g2 = f.mean(0)
    f12 = f - g1[:, None] - g2[None] + f0
    return {
        "f0": f0.norm().item(),
        "f1": (g1 - f0).norm(dim=-1).mean().item(),
        "f2": (g2 - f0).norm(dim=-1).mean().item(),
        "f12": f12.norm(dim=-1).mean().item(),
    }
