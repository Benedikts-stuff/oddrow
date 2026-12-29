# <img src="https://huggingface.co/BNENGL/oddrow/resolve/main/logo.png" alt="" width="40" align="top"> OddRow: find the unusual rows in any table

**[Try it in your browser](https://huggingface.co/spaces/BNENGL/oddrow)** with your own CSV file. There is nothing to install, and your table is not uploaded.

![Three charts fill with normal readings of a pump: flow, temperature and power against speed. New readings then arrive one by one. Three of them are flagged and circled, one with too little flow, one too hot, one drawing too much power for its speed.](https://huggingface.co/BNENGL/oddrow/resolve/main/pump.gif)

*Made-up pump readings, real output of the model. No single value in the three faults shown leaves its normal range. Over 20
random versions of this example (59 of the 60 faults are like that), OddRow and Local Outlier Factor found all 60, with 14 and
16 false alarms in 1,140 normal readings. IsolationForest with the same `contamination` found none. The red numbers come from `model.explain`, the
words in the charts were written by hand.*

OddRow is a small pretrained network (1.95 million parameters, 7.8 MB) that finds outliers in tables it has never seen.
Show it normal data and it flags new rows that do not fit. Give it a mixed table and it ranks the rows by how unusual they are.
There is nothing to train and nothing to tune. With clean reference data it was more accurate than
[OutFormer](https://arxiv.org/abs/2602.03018), a pretrained network 23 times its size, on about two thirds of 1,502 public
datasets ([results](#results)). It has the interface of scikit-learn's `IsolationForest`:

```diff
- from sklearn.ensemble import IsolationForest
- model = IsolationForest(random_state=0)
+ from oddrow import OddRow
+ model = OddRow(random_state=0)
  labels = model.fit_predict(X)          # -1 outlier, 1 normal
  scores = model.score_samples(X)        # the lower, the more unusual
```

```bash
pip install oddrow
```

The weights are downloaded from `BNENGL/oddrow` on first use. A GPU is used if there is one, but not required.
Weights and model card: [Hugging Face](https://huggingface.co/BNENGL/oddrow).

## What it can do

| You have | Call |
|---|---|
| a table that may contain outliers, no labels | `OddRow().fit_predict(X)` |
| clean reference data and new rows | `OddRow().fit(X_ok, np.ones(len(X_ok))).predict(X_new)` |
| a few outliers you already know | `OddRow().fit(X, y)` with `y` = -1 known outlier, 1 known normal, 0 unknown |
| the question "why this row?" | `model.explain(rows)`, one number per cell |

Without any reference data, the same model looks for the rows that do not fit the rest of their own table:

![A table of 400 orders scrolls by. OddRow scores every row, the three most unusual ones slide out, and the odd cell in each is circled: a laptop for $11.49, a USB cable of 5.3 kg, headphones for $1,189.](https://huggingface.co/BNENGL/oddrow/resolve/main/demo.gif)

*The orders are made up and three errors were planted. The scores, the ranking and the circled cells are real output of the
model, the red notes were written by hand.*

`X` can be an array or a DataFrame with numbers, texts, dates and gaps. Texts are replaced by the frequency rank of
their value, dates by seconds, gaps by the median of the column. Drop ID columns and running numbers yourself.
[quickstart.ipynb](quickstart.ipynb) shows all four cases.

`predict` uses a fixed threshold unless you set `contamination`. If you care about how many rows are flagged, set it.
`n_estimators`, `max_samples` and similar arguments of `IsolationForest` are accepted and ignored.

## Results

All numbers are mean AUROC in %, over 3 seeds, higher is better, 50 is guessing. All methods saw exactly the same rows, at
most 10,000 per dataset. p is a two-sided paired Wilcoxon test over the datasets. The settings were fixed before the run.

**ADBench, OddBench and OvRBench together, 1,502 datasets**

| Method | no labels | mean rank | clean reference data | mean rank |
|---|---|---|---|---|
| **OddRow** | **69.2** | **6.64** | **79.0** | **4.78** |
| IsolationForest | 67.9 | 7.04 | 70.8 | 8.16 |
| INNE | 67.5 | 7.42 | 72.4 | 7.24 |
| ECOD | 66.8 | 8.37 | 66.9 | 10.77 |
| One-class SVM | 66.7 | 7.85 | 71.0 | 7.94 |
| LODA | 66.3 | 7.84 | 69.8 | 8.67 |
| k-NN | 64.7 | 7.46 | 74.9 | 5.77 |
| DTE-NP | 64.4 | 7.73 | 75.7 | 4.97 |
| LOF | 59.8 | 9.71 | 73.3 | 7.30 |

We compared 14 classical detectors, also COPOD, MCD, PCA, CBLOF, GMM and HBOS. OddRow is ahead of each of them in both
columns with p < 0.0001. The gap is moderate: without labels OddRow beats IsolationForest on 55% of the datasets, with clean
reference data on 74%.

**Each suite on its own**

| Suite | datasets | no labels: OddRow | best other | clean: OddRow | best other |
|---|---|---|---|---|---|
| ADBench | 57 | 72.2 (7th of 15) | INNE 74.0 | 83.8 | DTE-NP 83.3 |
| OddBench | 690 | 69.2 | IsolationForest 68.2 | 81.1 | DTE-NP 76.5 |
| OvRBench | 755 | 69.0 | IsolationForest 67.2 | 76.8 | DTE-NP 74.4 |

On ADBench alone, none of the differences without labels is significant after Holm correction, and with clean data OddRow is
level with DTE-NP (p = 0.50) and k-NN (p = 0.20).

**ADBench with the protocol used in the literature** (clean reference data, 57 datasets, published numbers of the others)

| Method | AUROC | p against OddRow |
|---|---|---|
| **OddRow**, 1.95 M parameters | 82.8 | |
| [OutFormer](https://arxiv.org/abs/2602.03018), 45.1 M parameters | 82.4 | 0.61 |
| DTE-NP | 81.5 | 0.29 |
| TabPFN-OD | 81.0 | 0.22 |
| k-NN | 80.9 | 0.12 |
| FoMo-0D | 79.9 | 0.03 |
| IsolationForest | 75.8 | 0.0001 |

OddRow and OutFormer are level here.

**Direct comparison with OutFormer.** [OutFormer](https://arxiv.org/abs/2602.03018) is a pretrained network with 45.1 million
parameters, 23 times as many as OddRow. We ran its published weights on the same rows, with clean reference data, which is what it
was built for:

| Suite | datasets | OddRow | OutFormer | OddRow better on | median difference | p |
|---|---|---|---|---|---|---|
| OddBench | 690 | 81.1 | 74.9 | 69% | +2.1 | < 0.0001 |
| OvRBench | 755 | 76.8 | 72.1 | 67% | +2.1 | < 0.0001 |
| ADBench | 57 | 83.8 | 82.2 | 54% | +0.6 | 0.21 |
| **All** | 1,502 | 79.0 | 73.7 | 67% | +2.0 | < 0.0001 |

OddRow is ahead on OddBench and OvRBench and level on ADBench. On half of the datasets the lead is below
2.0 points or OutFormer is better, the larger gap between the means comes from the other half. Mean average precision over all datasets
is 51.7 against 45.4. p is Holm-corrected over the five comparisons in this section.

How we ran it: the evaluation script in [its repository](https://github.com/psorus/Outformer) is empty (commit 9ae83ca), so
we followed the paper: mean over 50 contexts of up to 1,000 reference rows and 100 columns. On ADBench with the literature protocol
our run gives 82.0, the paper 82.4, and OddRow 82.8 (level, p = 0.27). The paper averages k-NN and DTE-NP over five values
of k. Computed that way (one seed), our OutFormer wins against them as often as in the paper, within 5 percentage points. The
exception is DTE-NP on OvRBench, with 37% wins instead of 44%.

**Known outliers as hints.** On our two development sets AUROC rises from 72.6 and 72.4 without labels to 88.0 and 83.6 with up
to 5 known outliers. These sets were also used to select the model, so the numbers may be slightly optimistic.

## How it works

The long version with pictures and formulas: [HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

Softmax attention computes `A = exp(l) / Z` and throws `Z` away. If the logits are negative distances, `Z` is a kernel
density estimate of the row, which is what outlier detection needs. OddRow keeps `log Z` and compares it with the values
of the neighbours. A fixed bandwidth gives a kernel density, a very narrow one the distance to the nearest row, and the
comparison with the neighbours is a soft form of the local outlier factor. The network chooses distance and bandwidth for every
row by itself. The result does not depend on the order or the scale of the columns.

**Architecture.** A transformer over rows, without position or column embeddings. Every row attends to up to 1,024 reference rows.

![Architecture. Top: a table with reference rows and a row to score is described by fixed formulas, 60 numbers per row and 12 distances to every reference row, then embedded, passed through 8 layers and turned into one score. Bottom, inside one layer: softmax over distances, content and trust gives the weighted values, log Z and log Z of the neighbours, which are mixed, added to the row and followed by an MLP.](docs/architecture.png)

| Property | Value |
|---|---|
| Input per row | 60 numbers from fixed formulas, for any number of columns |
| Input per pair of rows | 12 distances: 6 measures, linear and logarithmic |
| Layers, width, heads | 8, 128, 16 |
| MLP | 384, GELU, pre-norm |
| Output | one score per row |
| Parameters | 1,947,265, single precision, 7.8 MB |

**Training.** A real outlier is usually a rare value of something you cannot see: fraud, disease, a defect. So we take a
real public table, hide one column, make one of its values rare, and let the network find those rows. This gave
13,523 tasks from 2,321 tables. Model selection used two separate development sets, never the test suites.

**Data sources.** The tables come from public collections: Rdatasets, the plotly datasets, TidyTuesday, FiveThirtyEight,
SurvSet, CORGIS, the regression part of PMLB and a few smaller GitHub repositories. [DATA_SOURCES.md](DATA_SOURCES.md) lists every one. The licences of the individual tables differ, so the tables are not
redistributed. Before training, all tables were compared by cell content with ADBench, OddBench, OvRBench and our
development sets, and 155 of 3,050 were left out. The check cannot recognise copies that consist only of columns with
fewer than 25 distinct values.

## Check it yourself

```bash
git clone https://github.com/Benedikts-stuff/oddrow && cd oddrow
pip install -e ".[test]" pyod
pytest -q tests
python training/benchmark.py BNENGL/oddrow --suite adbench      # downloads about 600 MB
```

The benchmark runs OddRow and the 14 classical detectors on the same rows and prints means, ranks and p-values. `--suite all` adds OddBench
and OvRBench (another 2.7 GB). A GPU helps a lot.

The comparison with OutFormer (downloads its weights, about 15 minutes per seed for OddBench on an RTX 3090):

```bash
python training/benchmark.py BNENGL/oddrow --suite oddbench --settings clean
python training/outformer.py test ens oddbench clean 0          # last number: seed 0, 1 or 2
python training/outformer.py summary ens
```

`training/` also holds the training code: `tasks.py` turns tables into exercises, `train.py` trains, `overlap.py` finds training
tables that also occur in a test suite. The tables themselves are not included because their licences differ, so `train.py` does not
run out of the box. [DATA_SOURCES.md](DATA_SOURCES.md) lists where they come from.

## Limits

- **Not the best on every table.** Without labels, IsolationForest is better on about 45% of the datasets. If you have labels for a
  few rows, compare.
- **Slower than IsolationForest.** `fit_predict` on 10,000 rows and 10 columns took 0.2 s on an RTX 3090, 1.6 s on 8 threads
  of a Ryzen 9 5950X, and 0.1 s with IsolationForest. The time grows in proportion to the number of rows. Checking new
  rows against fitted data is quick: on the same CPU the first call took 0.3 s, after that one row took 3 ms and 1,000 rows
  0.13 s.
- **Average precision.** Without labels on OddBench, six classical detectors, IsolationForest among them, have a higher AUPRC.
- **Fixed threshold.** On our development tables the default threshold of `predict` flagged 12% of the rows, and 29% of those
  were true outliers (IsolationForest: 31% and 19%). Set `contamination` or work with the scores.
- **Large tables.** Every row is compared with a random sample of 1,024 rows, and tables with more than 1,024 columns are
  sampled too. Raise `context` and `bags` to use more, at the cost of time.
- **Related training data.** Four training tables are 3-D projections of CIFAR and Fashion-MNIST images, which also appear in
  ADBench in another form. We found this after training. Without those two datasets the results are the same (69.2 for all
  suites without labels, 82.8 with the literature protocol).
- An unusual row is not necessarily an error or fraud. Have a person check before acting on it.

## Related work

Pretrained networks for outlier detection existed before: [FoMo-0D](https://arxiv.org/abs/2409.05672) and
[OutFormer](https://arxiv.org/abs/2602.03018) for clean reference data, and [ICLAD](https://arxiv.org/abs/2603.19497),
which also covers unlabelled, clean and partly labelled data with one model. All three were trained on synthetic data.
OddRow differs in keeping the attention normaliser and in training on real tables with a hidden column.
OddBench and OvRBench come from [MacrOData](https://arxiv.org/abs/2602.09329), ADBench from
[Han et al. 2022](https://arxiv.org/abs/2206.09426).
