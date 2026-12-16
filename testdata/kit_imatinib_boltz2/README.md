# A prediction by Boltz-2: c-Kit with imatinib

The complex of PDB entry 1T46 (`../kit_imatinib`), predicted by Boltz-2 from its sequence and the ligand's code.
Data to show how bindview draws a model's confidence. **These are predictions, not measurements.** 1T46 came out
in 2004, long before the end of Boltz-2's training data, so the model has most likely seen this complex.

* `model.cif.gz`: the first sample, the one Boltz-2 ranks highest. Its residues are numbered as in 1T46
  (`renumber.py`), so the README's figure names the residues the crystal's figure names. Only the author numbers
  differ from `boltz/input_model_0.cif.gz`.
* `boltz/`: all five samples exactly as Boltz wrote them, packed (gzip, no time stamp), each with its
  `confidence_*.json` and `plddt_*.npz`. Boltz numbers the residues from 1.
* `input.yaml`: the input. The protein is entity 1 of 1T46 exactly as the RCSB serves it (313 residues, sha256 of
  the one-letter string `4e4e940c8a211296ab15b0b0d09c8342515094ef230d19cdecb15aedc9eb42a0`). The ligand is the
  chemical component STI, so its 37 atoms keep their names from the CCD.
* `boltz/pae_input_model_0.npz`: the matrix of predicted aligned errors of sample 0, the one figure of a ligand's
  PAE and of its ipSAE in the tests. Boltz writes it as 350 by 350 float32 (350 tokens: 313 residues of the protein
  and the 37 heavy atoms of imatinib, each its own token), 435 KB; **the values here are rounded to 0.01 Å**, which
  halves the file to 218 KB and moves the ipSAE of the ligand by 0.0002 (0.92719 against 0.92701 unrounded). Nothing
  bindview draws from it shows a hundredth of an ångström: a contact's tag is a whole one.
* Not in the repository: the alignment (15,018 sequences), the other four PAE matrices, every PDE matrix, and
  Boltz's processed inputs.

## How it was made

Boltz 2.2.1 from PyPI, with its default checkpoint `boltz2_conf.ckpt` (sha256
`090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1`). It ran on one NVIDIA L40S under PyTorch 2.5.1
and CUDA 12.1:

```
boltz predict input.yaml --out_dir out --use_msa_server --diffusion_samples 5 --seed 0 \
    --output_format mmcif --write_full_pae --no_kernels
```

Everything else was left at Boltz's defaults: 3 recycling steps, 200 sampling steps, the model's own step scale,
up to 8,192 alignment sequences, and no templates, constraints or affinity. The alignment came from the ColabFold
server (`api.colabfold.com`). That is a live query, so a new run may get another alignment.

`--no_kernels` takes Boltz's plain PyTorch path. It was needed because the installed cuequivariance kernels
would not load. Where they load, leave it out.

## What the model says of itself

| sample | confidence score | ligand ipTM | pLDDT of the ligand's atoms (min / mean / max) |
|---|---|---|---|
| 0 | 0.948 | 0.990 | 91.4 / 97.2 / 98.8 |
| 1 | 0.943 | 0.990 | 91.4 / 97.2 / 98.8 |
| 2 | 0.943 | 0.991 | 91.1 / 97.2 / 98.9 |
| 3 | 0.940 | 0.990 | 91.0 / 97.1 / 98.8 |
| 4 | 0.940 | 0.991 | 91.2 / 97.1 / 98.8 |

The pLDDT is 0 to 100 in the model files and 0 to 1 in `plddt_*.npz`. `protein_iptm` is 0 because there is
only one protein chain. Laid on 1T46 by 297 Cα atoms (RMSD 0.89 Å), imatinib in sample 0 lies 0.45 Å (RMSD over
its 37 atoms) from imatinib in the crystal.

Boltz-2's code and checkpoints are under the MIT licence. The input is from the PDB, which is in the public domain
(CC0 1.0). The files here are part of this repository, under its licence.
