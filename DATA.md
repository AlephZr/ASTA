# ASTA 20% training subset

The 13,669 rows are derived from [MMathCoT-1M](https://huggingface.co/datasets/URSA-MATH/MMathCoT-1M), published by URSA-MATH (Luo et al., arXiv:2501.04686) under GPL-3.0. See data/LICENSE. We preserve the selected conversations and their order and convert image references to relative paths. Download the source images from the links in the upstream dataset card and preserve their directory structure. Sample IDs are zero-based indices into the filtered 68,345-row candidate pool built by tools/prepare_mmathcot.py.
