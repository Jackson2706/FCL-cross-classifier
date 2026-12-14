# feddms environment (recorded 2026-12-12)

| item | value |
|---|---|
| GPU | NVIDIA GeForce RTX 3090 (24576 MiB) |
| NVIDIA driver | 550.107.02 (max CUDA 12.4) |
| Python | 3.12.16 |
| torch | 2.6.0+cu124 (CUDA 12.4, cuDNN 90100) |
| compute capability | (8, 6) |
| RAM | 125 GiB (prompt assumed 32) |
| disk free at setup | 23G of 916G |

## Deviations from the prompt's environment.yml
- cu124 instead of cu126: the driver (550.107) supports CUDA ≤ 12.4. torch is pinned to 2.6.0+cu124, the last cu124 release (the prompt's suite ran on torch 2.15 / Python 3.13).
- Created from conda-forge only (`--override-channels`): the Anaconda defaults channels require a ToS acceptance, which was not given on Jackson's behalf.
- `conda env export` warns that the 105 pip packages can't be conda-locked; `requirements.lock` is the authoritative pin.

## Lock files (sha256)
- `envs/feddms.environment.lock.yml` `f84a69022b46f9fe7322329a8f881f2b6327d6901a44add2f7271b3efce93bb8`
- `envs/feddms.conda-explicit.txt` `1d86984f4737e2a0d3dcfa38ef5527fcf53cfec18d399ca2448cb78ee3502fed`
- `requirements.lock` `5b0392746d2907403576e662921d408c1eb7897aabe0c61cf9a87152fc93ca68`
- `requirements.txt` `56b8f8fbe310a631f4684e5f07fe093701ab3cf2a2f42b4fa3514db1bed6e0d6`
- `requirements-diagnostic.txt` `e30657f59fd7c544122934707f7e87817ed398bf727ccc69c7016f9cf2b2d57c`
- `environment.yml` `8266509a2c03e0ec2b46a96bab44960ad961736d009bd8224f7255b9d5b1383e`
