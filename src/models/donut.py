import random
from collections import defaultdict
from typing import Literal

import torch
from PIL.Image import Image
from transformers import DonutProcessor, VisionEncoderDecoderModel

from src.data.vqa_dataset import VQASample


class Donut:
    def __init__(
        self,
        device: str = "cuda:0",
        seed: int = 0,
    ):
        self.processor = DonutProcessor.from_pretrained(
            "naver-clova-ix/donut-base-finetuned-docvqa",
        )
        self.processor.tokenizer.padding_side = "right"

        self.model = VisionEncoderDecoderModel.from_pretrained(
            "naver-clova-ix/donut-base-finetuned-docvqa",
            device_map=device,
            attn_implementation="eager",
        )
        self.model.eval()

        self.rng = random.Random(seed)

    def _prompts(self, questions: list[str]) -> list[str]:
        return [f"<s_docvqa><s_question>{q}</s_question><s_answer>" for q in questions]

    def _pixels(self, images: list[Image]) -> torch.Tensor:
        pixel_values = self.processor(
            images=[image.convert("RGB") for image in images], return_tensors="pt"
        ).pixel_values
        return pixel_values.to(self.model.device, self.model.dtype)

    def _tokenize(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.processor.tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt")
        return encoded.input_ids.to(self.model.device), encoded.attention_mask.to(self.model.device)

    def _answers(
        self,
        sample: list[VQASample],
        which: Literal["first", "random"],
    ) -> list[str]:
        if which == "first":
            return [s.answers[0] for s in sample]
        if which == "random":
            return [self.rng.choice(s.answers) for s in sample]
        raise ValueError(f"unknown answer selection: {which!r}")

    def _tokenize_with_answers(
        self,
        prompts: list[str],
        answers: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokenizer = self.processor.tokenizer
        ids, mask = self._tokenize([f"{p}{a}</s_answer></s>" for p, a in zip(prompts, answers)])
        n_prompt = torch.tensor(
            [len(tokenizer(p, add_special_tokens=False).input_ids) for p in prompts],
            device=ids.device,
        )
        return ids, mask, n_prompt

    @torch.no_grad()
    def forward_prompt(
        self,
        sample: list[VQASample],
        perplexity: Literal["self", "first", "random"] = "self",
    ) -> tuple[list[str], torch.Tensor, torch.Tensor]:
        """Generate the first token.

        Args:
            - sample: list of VQA examples to run in a single batch.
            - perplexity: token to score: the predicted one ("self"), or the first token
              of the first or a random reference answer ("first", "random").

        Returns:
            - predicted: predicted token.
            - perplexities: perplexity of the scored token.
            - positions: id of the predicted token in its own sequence.
        """
        images = [s.image for s in sample]
        questions = [s.question for s in sample]

        tokenizer = self.processor.tokenizer
        prompts = self._prompts(questions)
        ids, mask = self._tokenize(prompts)
        positions = mask.sum(1) - 1

        outputs = self.model(
            pixel_values=self._pixels(images),
            decoder_input_ids=ids,
            decoder_attention_mask=mask,
            use_cache=False,
        )

        batch = torch.arange(len(sample), device=ids.device)
        log_probs = outputs.logits[batch, positions].float().log_softmax(-1)
        tokens = log_probs.argmax(-1)
        predicted = tokenizer.batch_decode(tokens[:, None])

        if perplexity == "self":
            target = tokens
        else:
            answers = self._answers(sample, perplexity)
            full_ids, _, n_prompt = self._tokenize_with_answers(prompts, answers)
            target = full_ids[batch, n_prompt]

        perplexities = (-log_probs.gather(1, target[:, None]).squeeze(1)).double().exp()
        return predicted, perplexities, positions

    @torch.no_grad()
    def teacher_forcing(
        self,
        sample: list[VQASample],
        answer: Literal["first", "random"] = "first",
    ) -> tuple[list[str], torch.Tensor]:
        """Predict each answer token given the reference answer prefix.

        Args:
            - sample: list of VQA examples to run in a single batch.
            - answer: reference answer fed to the decoder ("first" or "random").

        Returns:
            - texts: predicted answers, one token per reference position.
            - positions: id of the last prompt token in its own sequence.
        """
        images = [s.image for s in sample]
        questions = [s.question for s in sample]
        answers = self._answers(sample, answer)

        tokenizer = self.processor.tokenizer
        prompts = self._prompts(questions)
        ids, mask, n_prompt = self._tokenize_with_answers(prompts, answers)

        outputs = self.model(
            pixel_values=self._pixels(images),
            decoder_input_ids=ids,
            decoder_attention_mask=mask,
            use_cache=False,
        )

        predicted = outputs.logits.argmax(-1)
        lengths = mask.sum(1)
        texts = [
            tokenizer.decode(predicted[b, n - 1 : lengths[b] - 1], skip_special_tokens=True)
            for b, n in enumerate(n_prompt.tolist())
        ]
        return texts, n_prompt - 1

    @torch.no_grad()
    def generate(
        self,
        sample: list[VQASample],
        max_new_tokens: int = 128,
    ) -> list[str]:
        """Generate the full answer autoregressively.

        Args:
            - sample: list of VQA examples, batched by prompt length.
            - max_new_tokens: maximum number of generated tokens per answer.

        Returns:
            - answers: generated answers, in the same order as sample.
        """
        images = [s.image for s in sample]
        questions = [s.question for s in sample]

        tokenizer = self.processor.tokenizer
        prompts = self._prompts(questions)

        groups: dict[int, list[int]] = defaultdict(list)
        for b, prompt in enumerate(prompts):
            groups[len(tokenizer(prompt, add_special_tokens=False).input_ids)].append(b)

        results = [""] * len(prompts)
        for length, members in groups.items():
            ids, _ = self._tokenize([prompts[b] for b in members])
            outputs = self.model.generate(
                pixel_values=self._pixels([images[b] for b in members]),
                decoder_input_ids=ids,
                max_length=length + max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )  # ty: ignore[invalid-argument-type, missing-argument]
            for b, sequence in zip(members, outputs):
                results[b] = tokenizer.decode(sequence[length:], skip_special_tokens=True)
        return results
