import json
from pathlib import Path

import numpy as np
import torch
from gears import PertData
from scgpt.model import TransformerGenerator
from scgpt.tokenizer.gene_tokenizer import GeneVocab


SPECIAL_TOKENS = ["<pad>", "<cls>", "<eoc>"]
MODEL_DIR = Path("/Users/adityasriram/Documents/scGPT_human")
DATA_DIR = Path("gears_data")

pert_data = PertData(str(DATA_DIR))
pert_data.load(data_name="norman")
pert_data.prepare_split(split="simulation", seed=10)

vocab = GeneVocab.from_file(MODEL_DIR / "vocab.json")
for token in SPECIAL_TOKENS:
    if token not in vocab:
        vocab.append_token(token)
vocab.set_default_index(vocab["<pad>"])

genes = pert_data.adata.var["gene_name"].tolist()
gene_ids = np.array([vocab[g] if g in vocab else vocab["<pad>"] for g in genes], dtype=int)

with open(MODEL_DIR / "args.json") as f:
    cfg = json.load(f)

model = TransformerGenerator(
    len(vocab),
    cfg["embsize"],
    cfg["nheads"],
    cfg["d_hid"],
    cfg["nlayers"],
    nlayers_cls=cfg["n_layers_cls"],
    n_cls=1,
    vocab=vocab,
    dropout=0.2,
    pad_token="<pad>",
    pad_value=0,
    pert_pad_id=2,
    do_mvc=False,
    cell_emb_style="cls",
    mvc_decoder_style="inner product, detach",
    use_fast_transformer=True,
)

state = torch.load(MODEL_DIR / "best_model.pt", map_location="cpu")
model_state = model.state_dict()
matching = {
    k: v for k, v in state.items()
    if k in model_state and tuple(v.shape) == tuple(model_state[k].shape)
}
missing_from_ckpt = sorted(set(model_state) - set(state))
unexpected = sorted(set(state) - set(model_state))

print("checkpoint:", MODEL_DIR / "best_model.pt")
print("adata shape:", pert_data.adata.shape)
print("genes in vocab:", int(np.sum(np.array([g in vocab for g in genes]))), "/", len(genes))
print("checkpoint keys:", len(state))
print("model keys:", len(model_state))
print("shape-compatible keys:", len(matching))
print("first missing keys:", missing_from_ckpt[:30])
print("first unexpected keys:", unexpected[:30])
print("state keys containing 'pert':", [k for k in state if "pert" in k.lower()][:30])
print("model keys containing 'pert':", [k for k in model_state if "pert" in k.lower()][:30])
print("state keys containing 'decoder':", [k for k in state if "decoder" in k.lower()][:30])
print("model keys containing 'decoder':", [k for k in model_state if "decoder" in k.lower()][:30])
