"""Where training text comes from, turned into one token stream.

``load_text`` takes any Hugging Face dataset (Hub repo or local files) with a
text column. ``tokenize_to_stream`` joins its documents into a 1-D tensor of
ids separated by EOS, which ``flowlm.data.windows`` then samples from. Presets like
``openwebtext`` are just arguments to ``load_text``.
"""

import torch
from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase


def load_text(
    path: str,
    data_files: str | list[str] | None = None,
    split: str = "train",
    text_column: str = "text",
    num_docs: int | None = None,
) -> Dataset:
    """A dataset with a single ``text`` column (``path`` as in ``load_dataset``)."""
    ds = load_dataset(path, data_files=data_files, split=split)
    if not isinstance(ds, Dataset):
        raise TypeError(f"expected a Dataset, got {type(ds).__name__}")
    if num_docs is not None:
        ds = ds.select(range(num_docs))
    if text_column != "text":
        ds = ds.rename_column(text_column, "text")
    return ds.select_columns(["text"])


def openwebtext(shard: int = 0, num_docs: int | None = None) -> Dataset:
    """One of the 80 OpenWebText parquet shards."""
    return load_text(
        "Skylion007/openwebtext",
        data_files=f"plain_text/train-{shard:05d}-of-00080.parquet",
        num_docs=num_docs,
    )


def tokenize_to_stream(
    texts: Dataset, tokenizer: PreTrainedTokenizerBase
) -> torch.Tensor:
    """Tokenize every document and join them into one int32 stream, EOS-separated."""
    eos = tokenizer.eos_token_id
    if not isinstance(eos, int):
        raise ValueError("tokenizer has no EOS token")
    ids = texts.map(
        lambda b: {"ids": [x + [eos] for x in tokenizer(b["text"])["input_ids"]]},
        batched=True,
        remove_columns=["text"],
    )
    flat = ids.data.column("ids").combine_chunks().flatten()  # Arrow, no Python loop
    return torch.from_numpy(flat.to_numpy().astype("int32"))  # copy: Arrow is read-only
