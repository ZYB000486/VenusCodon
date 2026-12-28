# VenusCodon

Core model, training, masked diffusion inference, and dataset-partitioning code for **VenusCodon**, a host-conditioned masked diffusion model for yeast coding sequence (CDS) design and representation learning.

## Repository Structure

- `src/`
  - `model.py`: Joint ESM-2 protein encoder and 16-layer host-conditioned bidirectional Transformer codon decoder.
  - `codon.py`: 66-token codon vocabulary and synonymous codon masking utilities (NCBI Translation Table 1).
  - `data.py`: Packed dataset loader and host-token handling.
- `train_y1000.py`: Two-stage masked diffusion training script (Stage 1 pre-training on Seen species; Stage 2 fine-tuning on High-expression).
- `infer_udlm.py`: Parallel masked diffusion inference and CDS generation script.
- `scripts/`
  - `build_y1000_minimal_csv.py`: Curates Y1000+ protein--CDS pairs and strain phylogeny metadata.
  - `build_leftout_highcsi.py`: Constructs the Seen species, Held-out species, and phylogenetic clade partitions.
  - `score_packed.py` / `select_high_expression.py`: Expression scoring and High-expression split selection.
- `metadata/`
  - `packed_meta.json` and `packed_leftout_highcsi_meta.json`: Split metadata and clade-partition summaries.

## Environment

```bash
pip install -r requirements.txt
```

## Primary Public Datasets

Primary genome assemblies, CDSs, strain phylogenies, and downstream benchmarks are obtained directly from their public repositories:

- Y1000+ Project: [https://y1000plus.wei.wisc.edu/](https://y1000plus.wei.wisc.edu/)
- PaxDB 5.0: [https://pax-db.org/](https://pax-db.org/)
- Downstream yeast benchmarks: cited in the manuscript Methods section.

## License

Provided for non-commercial academic research use.
