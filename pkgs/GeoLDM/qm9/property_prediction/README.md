# QM9 property evaluator

The evaluator uses [E(n) Equivariant Graph Neural Networks](https://arxiv.org/abs/2102.09844) by Victor Garcia Satorras, Emiel Hoogeboom and Max Welling. The upstream project acknowledges financial support from Robert Bosch GmbH.

Run from this directory after [preparing QM9](../../../../README.md#qm9). The evaluator trains on the first half of the QM9 training split. Use the second half for conditional generation.

```bash
python main_qm9_prop.py --datadir "$PWD/../../../../data" --dataset qm9_first_half \
  --model_name egnn --property alpha --exp_name exp_class_alpha --lr 5e-4 --num_workers 2
```

For other properties, change both the property and experiment name. Pass the saved evaluator directory to `eval_conditional_qm9.py` via `--classifiers_path`.
