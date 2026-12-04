"""Cheap diagnostics plus inspectable records for optional external story judges."""

from collections import Counter
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class StoryRecord:
    id: str
    index: int
    prompt: str
    continuation: str
    reference: str
    generated_text: str
    token_count: int
    word_count: int
    eos_present: bool
    invalid_special_count: int
    invalid_utf8: bool
    repeated_trigram_fraction: float


@dataclass(frozen=True)
class StoryAggregate:
    num_total: int
    termination_rate: float | None
    nonempty_rate: float | None
    average_length: float | None
    average_word_count: float | None
    duplicate_rate: float | None
    distinct_1: float | None
    distinct_2: float | None
    repeated_trigram_fraction: float | None
    invalid_special_rate: float | None
    invalid_utf8_rate: float | None
    corpus_bleu: float | None
    bleu_signature: str | None
    data_manifest: dict
    records: list[StoryRecord]
    # BLEU without its brevity penalty: the geometric mean of n-gram precisions.
    corpus_bleu_no_bp: float | None = None
    bleu_brevity_penalty: float | None = None
    # MAUVE (core/evaluation/mauve.py) on TinyStories-33M features (higher is better),
    # and a reported-only MAUVE on GPT-2 Large features.
    mauve: float | None = None
    mauve_interval: dict | None = None
    mauve_kmeans_values: list | None = None
    mauve_kmeans_sd: float | None = None
    mauve_signature: dict | None = None
    mauve_gpt2_large: float | None = None
    mauve_gpt2_large_interval: dict | None = None
    mauve_gpt2_large_kmeans_values: list | None = None
    mauve_gpt2_large_kmeans_sd: float | None = None
    mauve_gpt2_large_signature: dict | None = None


class TinyStoriesMetrics:
    supports_variable_length = True

    def __init__(
        self,
        tokenizer,
        calculate_bleu=False,
        data_manifest=None,
        mauve=None,
        mauve_gpt2_large=None,
    ):
        self.tokenizer, self.records = tokenizer, []
        self.data_manifest = data_manifest or {}
        # Optional core.evaluation.mauve.MauveScorer instances.
        self.mauve, self.mauve_gpt2_large = mauve, mauve_gpt2_large
        self.bleu = None
        if calculate_bleu:
            from sacrebleu.metrics import BLEU

            self.bleu = BLEU()

    def load_records(self, records):
        """Add serialised records (e.g. several seeds' results.json) to be scored together."""
        fields = StoryRecord.__dataclass_fields__
        self.records.extend(StoryRecord(**{k: r[k] for k in fields}) for r in records)

    def update(self, samples, examples, indices, *, lengths=None):
        for row, (sample, example, index) in enumerate(zip(samples, examples, indices)):
            sample = sample.tolist() if hasattr(sample, "tolist") else list(sample)
            if lengths is not None:
                sample = sample[: int(lengths[row])]
            tail = sample[example["prompt_length"] :]
            eos = self.tokenizer.eos_token_id in tail
            if eos:
                tail = tail[: tail.index(self.tokenizer.eos_token_id)]
            invalid_utf8 = False
            try:
                self.tokenizer.decode_bytes(tail).decode("utf-8")
            except UnicodeDecodeError:
                invalid_utf8 = True
            text = self.tokenizer.decode(tail)
            words = re.findall(r"\b\w+\b", text.lower())
            trigrams = list(zip(words, words[1:], words[2:]))
            repeated = sum(n - 1 for n in Counter(trigrams).values())
            self.records.append(
                StoryRecord(
                    example["id"],
                    int(index),
                    example["prompt"],
                    text,
                    example["reference"],
                    example["prompt"] + text,
                    len(tail),
                    len(words),
                    eos,
                    sum(not 4 <= token < len(self.tokenizer) for token in tail),
                    invalid_utf8,
                    repeated / len(trigrams) if trigrams else 0.0,
                )
            )

    def compute(self):
        records, n = list(self.records), len(self.records)

        def mean(field):
            return sum(getattr(r, field) for r in records) / n if n else None

        words = [re.findall(r"\b\w+\b", r.continuation.lower()) for r in records]

        def distinct(order):
            grams = [g for ws in words for g in zip(*(ws[i:] for i in range(order)))]
            return len(set(grams)) / len(grams) if grams else None

        total = sum(r.token_count for r in records)
        bleu, signature, bleu_no_bp, brevity = None, None, None, None
        if self.bleu is not None and n:
            corpus = self.bleu.corpus_score(
                [r.continuation for r in records], [[r.reference for r in records]]
            )
            bleu, brevity = corpus.score, corpus.bp
            # score = 100 * bp * geometric mean of precisions; bp == 0 only for empty output.
            bleu_no_bp = corpus.score / corpus.bp if corpus.bp > 0 else 0.0
            signature = str(self.bleu.get_signature())
        extra = {}
        for name in ("mauve", "mauve_gpt2_large"):
            scorer = getattr(self, name)
            if scorer is not None and n:
                scored = scorer.score(
                    [r.prompt for r in records],
                    [r.continuation for r in records],
                    [r.reference for r in records],
                    [r.index for r in records],
                )
                extra.update(
                    {name + key[len("mauve") :]: value for key, value in scored.items()}
                )
        return StoryAggregate(
            n,
            mean("eos_present"),
            sum(bool(r.continuation.strip()) for r in records) / n if n else None,
            mean("token_count"),
            mean("word_count"),
            1 - len({r.continuation for r in records}) / n if n else None,
            distinct(1),
            distinct(2),
            mean("repeated_trigram_fraction"),
            sum(r.invalid_special_count for r in records) / total if total else None,
            mean("invalid_utf8"),
            bleu,
            signature,
            self.data_manifest,
            records,
            bleu_no_bp,
            brevity,
            **extra,
        )
