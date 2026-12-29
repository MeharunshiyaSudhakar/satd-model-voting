# Voting across different language models for SATD types

Classifies self-admitted technical debt (SATD) comments into five types: defect, design, documentation, requirement and test debt.

Three different models each choose a type, and the majority wins. If all three disagree, the first model decides.

| Voter | Base model | Training |
| --- | --- | --- |
| V1 | LLaMA-2-7B | LoRA, generates the label (the SALA approach of Arcelli Fontana et al., 2025) |
| V2 | Qwen2.5-Coder-1.5B | LoRA, with definitions of the five types in the prompt |
| V3 | RoBERTa-large | Fine-tuned with definition-guided and supervised contrastive losses |

## Results

5-fold cross-validation on 3,236 distinct Java comments. Copies of a comment never cross folds.

| Method | Macro-F1, main test | Macro-F1, repeat |
| --- | --- | --- |
| Base approach (V1 alone) | 0.684 | 0.676 |
| Three copies of V1, voting | 0.677 | 0.674 |
| **Three different models, voting** | **0.711** | **0.696** |

- Gain over the base approach: +0.027 (95% interval 0.011 to 0.043) on the main test and +0.020 (0.003 to 0.038) on the repeat.
- There is no clear gain on unseen projects or on C++ comments.
- The debt definitions and contrastive losses add no clear benefit. The gain comes from combining different models.
- The vote was chosen after exploratory results on the same data, then tested on new folds with the rule fixed in advance.

## Contents

- `notebooks/`: training and scoring, as run on Kaggle (two T4 GPUs), in this order:
  1. `SATD_fair_comparison`: exploratory comparison of all models
  2. `SATD_vote_confirmation`: main test and repeat
  3. `SATD_three_copies_control`: three copies of the base model
  4. `CppSATD_check` and `SATD_cpp_and_ablation`: C++ test, and models without definitions
  5. `SATD_cpp_seeds`: repeated training for the C++ test
- `predictions/`: one character per comment (0-4 = defect, design, documentation, requirement, test; u = no valid label), in the row order of the released files
- `results/`: the scores behind the tables
- `verify.py`: recalculates the main scores from the predictions

## Check the scores

```
pip install numpy pandas scikit-learn
git clone https://github.com/gssi/SALA-SATD
python verify.py SALA-SATD
```

## Data

The comments are not included. Java: https://github.com/gssi/SALA-SATD, based on Maldonado et al. (2017). C++: CppSATD, https://doi.org/10.5281/zenodo.15562944 (CC BY 4.0); its labels are in `predictions/cpp_seeds.json`.

## Archive

Archived on Zenodo: https://doi.org/10.5281/zenodo.25760145

## Use of AI

The experiments, code and analysis were done with the help of Claude (Anthropic).
