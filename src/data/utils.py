import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from typing import Dict, Optional, Union
import torch
import torch.distributed as dist


def configure_hf_cache(
    args_or_dir: Union[object, str, Path, None],
    *,
    fallback_tmp: bool = False,
    verbose: bool = True,
) -> None:
    """Set HF_HOME / HF_DATASETS_CACHE from args.hf_cache_dir or a path string."""

    if args_or_dir is None:
        return

    if hasattr(args_or_dir, "hf_cache_dir"):
        cache_dir = Path(args_or_dir.hf_cache_dir).expanduser().resolve()
        args_obj = args_or_dir
    else:
        cache_dir = Path(args_or_dir).expanduser().resolve()
        args_obj = None

    datasets_cache = cache_dir / "datasets"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        datasets_cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        if not fallback_tmp:
            raise
        cache_dir = Path("/tmp/nn_quant_hf_cache")
        datasets_cache = cache_dir / "datasets"
        cache_dir.mkdir(parents=True, exist_ok=True)
        datasets_cache.mkdir(parents=True, exist_ok=True)
        if args_obj is not None:
            args_obj.hf_cache_dir = str(cache_dir)
        if verbose:
            print(f"[hf_cache] default cache is not writable; using {cache_dir}")

    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_cache)
    if verbose:
        print(f"Hugging Face cache: {cache_dir}")


# Tokenizer used by each dataset's .bin files. Train and eval datasets must
# match, otherwise the token id spaces differ and PPL is meaningless.
DATASET_TOKENIZER = {
    "wikitext": "gpt2",
    "shakespeare-char": "char",
    "arxiv": "gpt2",
    "arxiv2000": "gpt2",
    "arxiv+wiki": "gpt2",
    "openwebtext2": "gpt2",
    "redpajama": "gpt2",
    "redpajamav2": "gpt2",
    "slimpajama": "gpt2",
    "slimpajama_chunk1": "gpt2",
    "c4": "llama2",
}


def get_dataset(args) -> Dict[str, np.ndarray]:
    """Fetch the right dataset given by the args.dataset parameter. The logic for each dataset is
    contained in its own python file. The expected format at the moment is a dictionary of np.memmap
    containing two keys: 'train' and 'val', corresponding to the tokenized training and validation data.
    """
    if args.dataset == "wikitext":
        from .wikitext import get_wikitext_data

        return get_wikitext_data(args.datasets_dir)
    if args.dataset == "shakespeare-char":
        from .shakespeare import get_shakespeare_data

        return get_shakespeare_data(args.datasets_dir)
    if args.dataset == "arxiv2000":
        from .arxiv import get_arxiv_2000

        return get_arxiv_2000(args.datasets_dir)
    if args.dataset == "arxiv":
        from .arxiv import get_arxiv_full

        return get_arxiv_full(args.datasets_dir)
    if args.dataset == "arxiv+wiki":
        from .arxiv import get_arxiv_full
        from .wikitext import get_wikitext_data

        arxiv_data = get_arxiv_full(args.datasets_dir)
        wiki_data = get_wikitext_data(args.datasets_dir)
        train_data = np.concatenate((arxiv_data["train"], wiki_data["train"]))
        val_data = np.concatenate((arxiv_data["val"], wiki_data["val"]))
        return {"train": train_data, "val": val_data}
    if args.dataset == "openwebtext2":
        from .openwebtext2 import get_openwebtext2_data

        return get_openwebtext2_data(args.datasets_dir)
    if args.dataset == "redpajama":
        from .redpajama import get_redpajama_data

        return get_redpajama_data(args.datasets_dir)
    if args.dataset == "redpajamav2":
        from .redpajama import get_redpajamav2_data

        return get_redpajamav2_data(args.datasets_dir)
    if args.dataset == "slimpajama":
        from .slimpajama import get_slimpajama_data

        return get_slimpajama_data(args.datasets_dir)
    if args.dataset == "slimpajama_chunk1":
        from .slimpajama import get_slimpajama_chunk1

        return get_slimpajama_chunk1(args.datasets_dir)
    if args.dataset == "c4":
        from .c4 import get_c4_data

        return get_c4_data(args.datasets_dir, 128)
    else:
        raise NotImplementedError(f"Unknow dataset key '{args.dataset}'")


def get_data_readers(args, verbose=True):
    eval_dataset = getattr(args, "eval_dataset", None)
    if eval_dataset == args.dataset:
        eval_dataset = None
    if eval_dataset is not None:
        # Fail fast, before any (potentially hours-long) dataset tokenization.
        assert DATASET_TOKENIZER[args.dataset] == DATASET_TOKENIZER[eval_dataset], (
            f"Tokenizer mismatch: --dataset {args.dataset} uses "
            f"'{DATASET_TOKENIZER[args.dataset]}' but --eval-dataset "
            f"{eval_dataset} uses '{DATASET_TOKENIZER[eval_dataset]}'. "
            "Val PPL would be computed over a different token id space."
        )

    data_srcs = get_dataset(args)
    val_src = data_srcs["val"]
    if eval_dataset is not None:
        eval_args = SimpleNamespace(
            dataset=eval_dataset, datasets_dir=args.datasets_dir
        )
        val_src = get_dataset(eval_args)["val"]
        if verbose:
            print(f"Eval dataset: '{eval_dataset}' (val split)")

    train_reader = DataReader(
        data_src=data_srcs["train"],
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        seed=args.data_seed,
        with_replacement=False,
        auto_shard=True,
        keep_in_ram=args.data_in_ram,
    )
    # Sequential val reader: eval always covers the same fixed, non-overlapping
    # windows (stride = sequence_length from token 0), independent of data_seed.
    val_reader = DataReader(
        data_src=val_src,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        seed=args.data_seed,
        with_replacement=False,
        auto_shard=False,
        keep_in_ram=args.data_in_ram,
        sequential=True,
    )
    if verbose:
        print(f"Num training tokens: {train_reader.num_tokens}")
        print(f"Num validation tokens: {val_reader.num_tokens}")
    return {"train": train_reader, "val": val_reader}


class DataReader:
    def __init__(
        self,
        data_src,
        batch_size,
        sequence_length,
        seed=1337,
        with_replacement=False,
        auto_shard=True,
        keep_in_ram=False,
        sequential=False,
    ):
        self.sequential = sequential
        if isinstance(data_src, (str, Path)):
            self.data_path = Path(data_src)
            self.keep_in_ram = keep_in_ram
            if keep_in_ram:
                self.data = np.array(
                    np.memmap(self.data_path, dtype=np.uint16, mode="r")
                )
            else:
                self.data = None
        elif isinstance(data_src, (np.ndarray, np.memmap)):
            self.data_path = None
            self.data = data_src
            self.keep_in_ram = True

        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.seed = seed
        self.with_replacement = with_replacement

        self.num_tokens = len(self._get_data())

        if auto_shard and dist.is_initialized():
            self.world_size = dist.get_world_size()
            self.rank = dist.get_rank()
            print(
                f"Distributed DataReader Initialized for Worker {self.rank}/{self.world_size}"
            )
        else:
            self.world_size = 1
            self.rank = 0

        # Sampling without replacement
        self.last_epoch = None
        self.order = None
        self.epoch_offset = None
        self.step = 0
        self.num_batches_of_seqlen = 0
        if not with_replacement:
            self._shuffle_epoch(0)

    def __len__(self):
        # Length in valid start indices for a sequence
        # Extra -1 to have a valid next token for the final token of the last idx
        return self.num_tokens - self.sequence_length - 1

    def _get_data(self):
        if self.data is not None:
            return self.data
        else:
            # Construct the memmap each time to avoid a memory leak per NanoGPT
            # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
            return np.memmap(self.data_path, dtype=np.uint16, mode="r")

    def __getitem__(self, idx):
        # Return the underlying datapoint, no random sampling, no worker sharding
        assert 0 <= idx < len(self)
        data = self._get_data()
        x = torch.from_numpy(data[idx : idx + self.sequence_length].astype(np.int64))
        y = torch.from_numpy(
            data[idx + 1 : idx + self.sequence_length + 1].astype(torch.int64)
        )
        return x, y

    def set_step(self, step):
        self.step = step

    def sample_batch(self):
        data = self._get_data()

        if self.with_replacement:
            idxs = self._sample_with_replacement(self.step)
        else:
            idxs = self._sample_without_replacement(self.step)
        self.step += 1

        xy = np.stack([data[i : i + self.sequence_length + 1] for i in idxs]).astype(
            np.int64
        )
        x = torch.from_numpy(xy[:, :-1]).contiguous()
        y = torch.from_numpy(xy[:, 1:]).contiguous()
        return x, y

    def _sample_with_replacement(self, idx):
        # Return an array of token indices of length self.batch_size
        # Sampled with replacement, can get repeats at any time
        seed = self.seed + idx * self.world_size + self.rank
        rng = np.random.default_rng(seed)
        return rng.integers(len(self), self.batch_size)

    def _shuffle_epoch(self, epoch):
        if self.sequential:
            # Fixed non-overlapping windows from token 0, identical every epoch
            # and independent of the seed. Used for deterministic evaluation.
            self.order = np.arange((len(self)) // self.sequence_length - 1)
            self.epoch_offset = 0
            self.last_epoch = epoch
            self.num_batches_of_seqlen = len(self.order) // self.batch_size
            return
        seed = self.seed + epoch
        rng = np.random.default_rng(seed)
        # Drop one sequence to allow different offsets per epoch:
        self.order = rng.permutation((len(self)) // self.sequence_length - 1)
        # Shift all sequences in this epoch by this amount:
        self.epoch_offset = rng.integers(self.sequence_length)
        self.last_epoch = epoch
        self.num_batches_of_seqlen = (
            len(self.order) // self.batch_size
        )  # Drops remainder batch

    def _sample_without_replacement(self, step):
        # Return an array of token indices of length self.batch_size
        # Sampled without replacement, cycle all sequences before potential repeats
        # Sequences are randomly offset in every epoch as well
        batch_idx = self.world_size * step + self.rank
        epoch_length = self.num_batches_of_seqlen

        epoch = batch_idx // epoch_length
        if epoch != self.last_epoch:
            self._shuffle_epoch(epoch)
        epoch_idx = batch_idx % epoch_length

        start = epoch_idx * self.batch_size
        end = start + self.batch_size
        return self.order[start:end] * self.sequence_length + self.epoch_offset

    def num_batches(self):
        if self.with_replacement:
            return self.num_tokens // self.batch_size
        return self.num_batches_of_seqlen
