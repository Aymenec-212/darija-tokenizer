# How GPT-2's tokenizer handles Moroccan Darija

In this notebook, we measure BPE tokenizer's compression rate on Moroccan Darija.

**Finding:** GPT-2's BPE provides no meaningful compression over Darija. Its merge
process reached the character level (one token = one character).
the first logical hypothesis is it never accumulated enough
frequency of darija words to build subword or word units. On English, the same encoder
reaches whole-word merges.

## Results

| Measurement | Darija | English | Ratio |
|---|---|---|---|
| Tokens per word | 5.91 | 1.30 | 4.5× |
| Characters per token | 1.02 | 4.30 | 4.2× |
| Unique token types (20,479 chars) | 110 | 1,416 | 12.9× |
| Token stream that is byte fragments | 46.4% | ~0% | — |



## Why this happens

GPT-2's BPE operates on UTF-8 bytes, and its merges were learned by frequency on
WebText, which is overwhelmingly English. Arabic characters occupy two bytes each.
Arabic sequences appeared often enough for the merge process to reassemble
*individual characters* from their byte pairs — and only for part of them, since 46%
of the emitted token stream is still incomplete UTF-8. It never got further.

The practical cost is threefold: ~4.5× sequence length for equivalent content, a
proportionally smaller effective context window, and model capacity spent learning to
compose characters into morphemes before any semantics can be learned.

## Null results


**Merge-order position — no effect.** Hypothesis: Darija tokens should cluster at low
token IDs, since GPT-2 assigns IDs in merge order and rare pairs merge late. Observed
medians were 3,686 (Darija) and 3,887 (English) — within ~5%. Plausible explanation:
the D8/D9 lead bytes are shared across *all* Arabic script, so those merges were
learned early despite Arabic being rare in the training corpus.

**Embedding norms — real but small.** Darija-reachable tokens have mean L2 norm 3.355
(sd 0.517, n=430) against 3.504 (sd 0.471, n=1,379) for English-reachable tokens.
Statistically clear given the sample sizes, but Cohen's d ≈ 0.3 — a small effect, and
weaker evidence than the fertility and vocabulary-reach measurements. Both groups sit
below the all-token mean of 3.959, which is a selection artefact rather than a
finding: set-difference selects rare tokens by construction.

**PCA separation — real but shallow.** Darija-reachable and English-reachable tokens
occupy distinct regions of GPT-2's trained embedding space. Expected, since byte
fragments are a structurally different kind of object from word tokens. Does not
independently support the main claim.

## Data

[Goud-sum](https://huggingface.co/datasets/Goud/Goud-sum) — 158k article/headline
pairs from the Moroccan news site Goud.ma ([Issam & Mrini, AfricaNLP @ ICLR
2022](https://openreview.net/forum?id=BMVq5MELb9)).

Per the dataset authors, headlines are consistently Moroccan Darija while article
bodies are code-switched — Darija, MSA, or a mix. **This analysis pools both fields
deliberately.** The object of study is Moroccan written Arabic as it actually appears,
not a curated dialect sample. That choice narrows what can be claimed (see
Limitations) but keeps the corpus honest.


## Normalisation

Applied unconditionally:

- NFKC normalisation **first** — recomposes decomposed letters and flattens
  presentation-form ligatures.
- Strip tashkeel (U+064B–U+0655, U+0670) and tatweel (U+0640).
- Unify alef variants: أ إ آ ٱ → ا.
- Arabic digits → ASCII.


## Limitations

- **One tokenizer.** GPT-2 only. Nothing here generalises to Llama, Qwen, or
  Arabic-specific tokenizers.
- **One corpus, one publication.** News register from a single Moroccan outlet. Social
  media Darija, which is where most of the language is actually written, is not
  represented.
- **Arabic script only.** Arabizi (Latin-script Darija) is a substantially different
  tokenization problem and is not addressed.
- **Nothing was trained.** These are tokenizer statistics. No claim is made about
  downstream model performance.
- **Dialect vs MSA is not separated.** Both were pooled by design, so no claim can be
  made about whether the tokenizer treats dialect differently from standard Arabic.

## Next

Rerun the fertility, vocabulary-reach, and fragment measurements against other open source tokenizers
Qwen, and AraBERT tokenizers.

## Reproducing

```bash
git clone <this-repo>
cd darija-tokenizer
uv sync
uv run jupyter lab
```

The notebook expects a clone of
[rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) as a sibling
directory for the English reference text (`the-verdict.txt`). Adjust the `VERDICT` if you don't wish to clone this repo.

Dependencies: `tiktoken`, `datasets`, `numpy`, `matplotlib`, `scikit-learn`,
`transformers` (the last only for the embedding-geometry section).