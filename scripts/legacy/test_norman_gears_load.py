from pathlib import Path

from gears import PertData


data_dir = Path("gears_data")
data_dir.mkdir(exist_ok=True)

pert_data = PertData(str(data_dir))
pert_data.load(data_name="norman")
pert_data.prepare_split(split="simulation", seed=10)
pert_data.get_dataloader(batch_size=64, test_batch_size=64)

adata = pert_data.adata
print("loaded", adata.shape)
print("conditions", adata.obs["condition"].nunique())
print("has POU3F2+ctrl", bool((adata.obs["condition"] == "POU3F2+ctrl").any()))
print("has SAMD1+ZBTB1", bool((adata.obs["condition"] == "SAMD1+ZBTB1").any()))
print("test subgroup sizes", {k: len(v) for k, v in pert_data.subgroup["test_subgroup"].items()})
