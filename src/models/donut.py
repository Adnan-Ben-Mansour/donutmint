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

    @torch.no_grad()
    def forward_prompt(
        self,
        sample: list[VQASample],
        perplexity: Literal["first", "random"] | None = None,
    ) -> tuple[list[str], torch.Tensor | None, torch.Tensor]:
        """Generate the first token.

        Args:
            - sample: list of VQA examples to run in a single batch.

        Returns:
            - predicted: predicted token.
            - perplexities: perplexity score of that token.
            - positions: id of that token in its own sequence.
        """
        images = [s.image for s in sample]
        questions = [s.question for s in sample]

        tokenizer = self.processor.tokenizer
        ids, mask = self._tokenize(self._prompts(questions))
        positions = mask.sum(1) - 1

        outputs = self.model(
            pixel_values=self._pixels(images),
            decoder_input_ids=ids,
            decoder_attention_mask=mask,
            use_cache=False,
        )

        logits = outputs.logits[torch.arange(len(questions)), positions].float()
        predicted = tokenizer.batch_decode(logits.argmax(-1)[:, None])

        perplexities = None

        if perplexity:
            if perplexity == "first":
                answers = [s.answers[0] for s in sample]
            elif perplexity == "random":
                answers = [random.choice(s.answers) for s in sample]
            first = torch.tensor(
                [tokenizer(a, add_special_tokens=False).input_ids[0] for a in answers],
                device=logits.device,
            )
            perplexities = 1 / logits.softmax(-1).gather(1, first[:, None]).squeeze(1)

        return predicted, perplexities, positions

    @torch.no_grad()
    def teacher_forcing(
        self,
        images: list[Image],
        questions: list[str],
        answers: list[str],
    ) -> tuple[list[str], torch.Tensor]:
        tokenizer = self.processor.tokenizer
        prompts = self._prompts(questions)
        ids, mask = self._tokenize([f"{p}{a}</s_answer></s>" for p, a in zip(prompts, answers)])
        n_prompt = [len(tokenizer(p, add_special_tokens=False).input_ids) for p in prompts]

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
            for b, n in enumerate(n_prompt)
        ]
        return texts, torch.tensor(n_prompt, device=self.model.device) - 1

    @torch.no_grad()
    def generate(
        self,
        images: list[Image],
        questions: list[str],
        max_new_tokens: int = 128,
    ) -> list[str]:
        tokenizer = self.processor.tokenizer
        prompts = self._prompts(questions)

        groups: dict[int, list[int]] = defaultdict(list)
        for b, prompt in enumerate(prompts):
            groups[len(tokenizer(prompt, add_special_tokens=False).input_ids)].append(b)

        results = [""] * len(prompts)
        for length, members in groups.items():
            ids, _ = self._tokenize([prompts[b] for b in members])
            outputs = self.model.generate(  # ty: ignore
                pixel_values=self._pixels([images[b] for b in members]),
                decoder_input_ids=ids,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for b, sequence in zip(members, outputs):
                results[b] = tokenizer.decode(sequence[length:], skip_special_tokens=True)
        return results
