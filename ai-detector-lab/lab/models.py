"""Downloads and loads the small open models the lab uses.

The checkpoints are the original 2019 files on the Hugging Face S3 bucket. They
are old-style pickles, which can run code when opened, so they are converted to
safetensors with an unpickler that only accepts plain tensors.
"""
import json
import os
import pickle
import types
import urllib.request
from collections import OrderedDict
from pathlib import Path

import torch
import torch._utils

CACHE = Path(os.environ.get("DETECTOR_CACHE", Path(__file__).resolve().parent.parent / "cache"))
S3 = "https://s3.amazonaws.com/models.huggingface.co/bert"
TOKENIZER_FILES = {"gpt2": "gpt2", "gpt2-medium": "gpt2", "distilroberta-base": "roberta-base"}

_ALLOWED = {
    ("collections", "OrderedDict"): OrderedDict,
    ("torch._utils", "_rebuild_tensor"): torch._utils._rebuild_tensor,
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    ("torch", "FloatStorage"): torch.FloatStorage,
    ("torch", "LongStorage"): torch.LongStorage,
    ("torch", "ByteStorage"): torch.ByteStorage,
}


class _TensorOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return _ALLOWED[(module, name)]
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def _load_legacy(path):
    shim = types.ModuleType("tensor_only_pickle")
    shim.Unpickler = _TensorOnlyUnpickler
    shim.UnpicklingError = pickle.UnpicklingError
    shim.load = lambda f, **kw: _TensorOnlyUnpickler(f, **kw).load()
    return torch.load(path, map_location="cpu", pickle_module=shim, weights_only=False)


def _download(url, dest):
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def model_dir(name):
    """Return a local folder holding `name`, downloading it the first time."""
    from safetensors.torch import save_file

    folder = CACHE / name
    folder.mkdir(parents=True, exist_ok=True)
    tok = TOKENIZER_FILES[name]
    for remote, local in [(f"{name}-config.json", "config.json"),
                          (f"{tok}-vocab.json", "vocab.json"),
                          (f"{tok}-merges.txt", "merges.txt")]:
        if not (folder / local).exists():
            _download(f"{S3}/{remote}", folder / local)
    if not (folder / "model.safetensors").exists():
        print(f"Downloading {name} ...")
        old = folder / "pytorch_model.bin"
        _download(f"{S3}/{name}-pytorch_model.bin", old)
        state = {k: v.clone().contiguous() for k, v in _load_legacy(old).items()}
        save_file(state, folder / "model.safetensors", metadata={"format": "pt"})
        old.unlink()
    return folder


def load_gpt2(name="gpt2"):
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    folder = model_dir(name)
    model = GPT2LMHeadModel.from_pretrained(folder).eval()
    if fast_bf16():
        model.to(torch.bfloat16)
    return GPT2TokenizerFast.from_pretrained(folder), model


def fast_bf16():
    """True on CPUs with AMX, where half-size floats run about twice as fast."""
    try:
        return "amx_bf16" in Path("/proc/cpuinfo").read_text()
    except OSError:
        return False


def load_nltk():
    """WordNet and a part-of-speech tagger, used only by the humanizer."""
    import nltk

    folder = CACHE / "nltk_data"
    if str(folder) not in nltk.data.path:
        nltk.data.path.insert(0, str(folder))
    for path, package in [("corpora/wordnet", "wordnet"),
                          ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng")]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, download_dir=str(folder), quiet=True)
            nltk.data.find(path)


def read_json(path):
    return json.loads(Path(path).read_text())
