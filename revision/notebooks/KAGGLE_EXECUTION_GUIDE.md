# Kaggle execution guide

1. Attach the project/evaluation dataset used by the original notebook. Confirm the project root contains `src/`, `checkpoints/`, and the expected evaluation images. Do not install packages from the old destructive setup cells; select an environment matching the repository requirements.
2. Open `01_baseline_evidence_recovery_and_paired_significance.ipynb`. Read the evidence audit and configure paths. The notebook preserves the original audit cells, then adds conservative evidence packaging.
3. All expensive operations default to `False`. Standard CycleGAN training remains disabled. Do not enable inference without the genuine checkpoint, exact code, matching evaluation inputs and a recorded protocol.
4. `RUN_PAIRED_STATISTICS=True` does not bypass evidence gates. Current status is blocked because Standard CycleGAN per-image scores/IDs are missing. Provide genuine indexed outputs and affirmative protocol checks before implementing the paired test.
5. Existing revision CSVs/reports/figures are preserved in `revision/technical_revision/`; attach them as a Kaggle dataset if they are to be packaged by the Kaggle notebook. New Kaggle outputs go to `/kaggle/working/baseline_recovery_final/`. Existing files are never silently overwritten.
6. The final cell creates `/kaggle/working/baseline_recovery_final.zip`. Verify archive contents and logs before download.

No training or inference is run by default. FID/KID datasets and protocols must remain separate (FFHQ-250, CUFS-188 and distinct n=18 subsets).
