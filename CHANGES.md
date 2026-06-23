# Changes log — SnS2 neuromorphic notebooks

Edits made on 2026-06-23. Only correctness/clarity fixes — no scientific results
were invented. The raw measured device data is **not** present (see note at end).

## `Neuromorphic_Closed_Loop_test_1.ipynb`

### Cell 1 (closed-loop training)
1. **Data interface + placeholder.** Added `load_iv_data(path)` expecting a CSV
   with `Voltage`/`Current` columns (`IV_DATA_PATH = "Book1.csv"`). If the file
   is missing it prints a `WARNING` and falls back to a clearly-labelled
   **synthetic** I-V curve so the notebook runs end-to-end. The placeholder is
   NOT measured data and must be replaced before publishing.
2. **Frozen physical synapse rewritten.** The old code mutated the network
   output in place (`out[:, c] -= ...; out[:, c] += ...`) and then zeroed the
   gradient by hand in the training loop. Replaced with one out-of-place
   expression `out + (mem_weight - w)*act*onehot`. This replaces the synapse
   value AND makes the gradient on that weight cancel to exactly 0, so the
   physical synapse is frozen without any manual grad masking.
   - Verified: grad on `fc.weight[3,10]` = `0.0`; rest of `fc` still trains
     (max |grad| ≈ 0.16); forward replacement exact to ~3e-8.
   - The manual `param.grad[...] = 0` loop in the training loop was removed.
3. **Conductance basis fixed.** `G_min`/`G_max` are now computed from the same
   absolute-|V| basis the conductance reads use (previously from the signed raw
   `I/V`, which did not match the values being normalised).
4. **`get_voltage_from_conductance` fixed.** Now sorts by G so `np.interp` gets a
   monotonically-increasing x-axis (previously returned garbage).
5. **Renamed** `memristor_pixel_index` → `memristor_hidden_index` (in the active
   `after_hidden` path it indexes a hidden neuron 0..31, not an input pixel).
6. **`before_hidden` path** no longer mutates the dataloader tensor in place
   (out-of-place scaling vector instead).
7. Added `SEED = 0` (`torch.manual_seed` / `np.random.seed`) for reproducibility.
8. Guarded the hard-coded `accuracy_list[9]` print (was an IndexError risk if
   `epochs < 10`).

### Cell 2 (open-loop schedule + energy)
- Same frozen-synapse fix applied to its copy of `HybridNet.forward`; removed its
  manual grad-masking loop.
- Reuses the shared data loader / conductance helpers from cell 1.
- Energy block: added a note that the peripheral constants (ADC/DAC energy,
  interconnect, read/write times) are **illustrative** order-of-magnitude figures,
  not measured values. Only `G_read`/`G_write` come from the device I-V curve.

## `LTP_LTD_SnS2.ipynb`
1. **Crossed legend labels fixed** in both plotting cells: negative-voltage data
   is LTD (depression, −3 V), positive-voltage data is LTP (potentiation, +3 V).
   Previously the two labels were swapped.
2. **Write-pulse threshold fixed** in the second cell: `|V| > 10` → `|V| > 2`
   (the `>10` cut would discard all ±3 V write pulses; now matches the first cell).
   Pulled the threshold into a named constant `WRITE_THRESHOLD = 2.0`.

## `Memresister_classifier.ipynb`
- Not modified. Reviewed only — used to recover summary values (closed-loop run
  reached ~90.9% by epoch 616 on SnS2; the memristive weight toggles between two
  states ≈ 0.0023 and ≈ 0.23).

## Outstanding (decisions for the author)
- **Raw measured data is missing.** The CSVs (`SnS2.csv`, `CuOIV.csv`,
  `LTP and LTD_sns2.csv`) are Colab `/content/...` paths not present here, and the
  notebook outputs are PNG images + a few printed scalars — the full numeric
  arrays are not recoverable from the notebooks. Recover the originals from the
  Colab session / Google Drive / the saved `stitched_LTP_LTD_cycles.xlsx` /
  the SMU export before publishing.
  - Recovered scalars (for reference): G_on ≈ 0.785 nS, G_off ≈ 0.562 nS
    (90th/10th percentile); on/off ratio ≈ 1.4×; read margin ≈ 28.4%.
- **Single-synapse PoC framing** and a **frozen-network voltage/pulse sweep**
  ablation are still to be added (discussed, not yet implemented).
