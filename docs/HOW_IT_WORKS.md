# How OddRow works

OddRow rests on two ideas. Attention already computes how crowded the surroundings of a row are, and then divides that number
away: we keep it. And real tables already contain examples of rare things, hidden in their own columns: we train on those.

## 1. Attention measures density and throws it away

A row *i* looks at the rows *j* = 1 … *M* of a table. Let *D(i, j)* be the distance between two rows and *β* a positive number
that sets how fast attention fades with distance. Attention with distances as logits is

```math
A_{ij} = \frac{e^{-\beta D(i,j)}}{Z_i}, \qquad Z_i = \sum_{j=1}^{M} e^{-\beta D(i,j)} .
```

The weights *A* say **which** rows are the nearest. They always add up to 1, so they cannot say **how near** those rows are.
Move a row away from all others by the same amount, and every weight stays as it was:

![Left: 34 rows lie on a line, row A among them, row B away from the line. Middle: the attention weights of A and B are identical. Right: log Z is -1.4 for A and -6.7 for B.](idea_logz.png)

*Computed, not drawn. Row B lies at a right angle to the line, which adds the same amount to all of its squared distances. This
picture uses squared distances and shows log (Z / M).*

The missing information is in *Z*. Divided by the number of rows, it is a kernel density estimate, the textbook way to measure
how crowded a place is:

```math
f_i = \log \frac{Z_i}{M} = \log \Big( \frac{1}{M} \sum_{j=1}^{M} e^{-\beta D(i,j)} \Big) .
```

There is a second way to read it. For every softmax,

```math
-\log Z_i \;=\; \underbrace{\beta \sum_j A_{ij}\, D(i,j)}_{\text{how far away are my neighbours?}} \;-\; \underbrace{H(A_i)}_{\text{how many are there?}}
```

where *H* is the entropy of the weights. A row is unusual if its neighbours are far away or few. That is what an outlier is, and
an ordinary attention layer computes it and drops it. OddRow passes *f* on to the next layer.

## 2. Compared with whom?

A low density alone is not suspicious. In a loose group every row has distant neighbours. So each row also receives the average
density at its neighbours, weighted with the same attention:

```math
L_i = \sum_j A_{ij}\, f_j, \qquad L_i - f_i > 0 \;\Rightarrow\; \text{lonelier than its neighbours.}
```

![Three maps of the same table with a tight and a loose group of rows. Point P lies just outside the tight group, point Q inside the loose one. log Z alone puts P in the top 3.9% and Q in the top 4.7%. Against the neighbours: 0.2% and 7.5%. Trained OddRow: 0.1% and 17.8%.](idea_maps.png)

*P lies just outside the tight group, Q is an ordinary member of the loose group. "Top 3.9%" means that 3.9% of 2,000 new
normal rows look more unusual. The first two maps are the formulas above with β = 5, the third is the real output of the released model. This is one
made-up example. The benchmarks are in the [model card](https://huggingface.co/BNENGL/oddrow).*

Well-known detectors appear as simple settings of these two numbers:

| Setting | What it becomes |
|---|---|
| *f* with a fixed *β* | log of a kernel density estimate, exactly |
| *−f / β* with a very large *β* | distance to the nearest row |
| *L − f* | a soft form of the local outlier factor: density of the neighbours (geometric mean) divided by the own density |

The network is not tied to any of them. Each attention head mixes twelve views of distance (six measures, each linear and
logarithmic) with its own bandwidth per row, and can prefer or distrust single rows:

```math
\ell_{ij} = -\sum_{c=1}^{12} \beta_{ic}\, P_c(i,j) \;+\; \frac{q_i \cdot k_j}{\sqrt{d}} \;+\; t_j .
```

*β*, *q*, *k* and the trust *t* are computed from the rows. Trust matters when the table itself contains outliers, because they
should not vouch for each other. The released model stacks 8 such layers with 16 heads.

## 3. What does an outlier look like?

Density has no opinion on which kind of unusual matters. That has to be learned, and the usual obstacle is that nobody has
labelled outliers for thousands of tables. But a real outlier is often a rare value of something the table does not show: fraud,
a disease, a defect. Every public table can play this game:

![A table of orders with a column "returned". Most rows with "yes" are dropped so that the value becomes rare. Then the column is hidden, and the row that had "yes" has to be found.](idea_training.png)

*The numbers in this picture are made up. Training used 13,523 such exercises from 2,321 real tables. Sometimes the roles are
swapped, and in about one exercise in five the outliers are damaged copies of real rows instead.*

The network gives every row a number *s* and is trained with a loss that counts the rare and the normal rows equally. For this
loss, the best possible answer is known:

```math
s^*(x) = \log \frac{p_{\text{rare}}(x)}{p_{\text{normal}}(x)}
\;=\; \underbrace{-\log p_{\text{normal}}(x)}_{\text{density, close to } -\log Z} \;+\; \underbrace{\log p_{\text{rare}}(x)}_{\text{experience from thousands of tables}}
```

This is where the two ideas meet. The first term can be read off the table at hand, and *log Z* delivers it. The second term
cannot, because nobody knows the outliers of a new table. It is what training on hidden columns has to supply.

The same formula explains why a table that already contains outliers can work. If a share *π* of the rows are outliers, the network sees
the mixture *(1 − π) p_normal + π p_rare* instead of *p_normal*. Ranking by *p_rare / mixture* gives exactly the same order as ranking
by *p_rare / p_normal*. In theory nothing is lost. In practice the densities are only estimated, and it is harder.

## 4. How much does each idea bring?

We have only early measurements, one run each with a small network (0.22 million parameters) on our development tables. Mean AUROC in %:

| Trained on | no labels | clean reference |
|---|---|---|
| synthetic tables only | 66.8 | 75.1 |
| half and half | 69.8 | 77.4 |
| real tables with a hidden column | **70.9** | 77.4 |

| Network (real tables, longer training) | no labels | clean reference |
|---|---|---|
| without *log Z* and without the comparison with the neighbours | 70.5 | 76.0 |
| with both | 70.7 | **78.0** |

So far, real tables look like the larger step, and *log Z* helps mainly when the reference rows are clean. Without labels, the
difference of 0.2 is too small to mean anything. One reason why the network copes without *log Z* is that it also receives the distances to its nearest
neighbours as input. A proper comparison needs the full-size network and several runs.

## 5. What is not new

Kernel attention, density estimates and the local outlier factor are old, and pretrained networks for outlier detection existed
before: [FoMo-0D](https://arxiv.org/abs/2409.05672), [OutFormer](https://arxiv.org/abs/2602.03018) and
[ICLAD](https://arxiv.org/abs/2603.19497), all trained on synthetic data. OddRow differs from these three in keeping the
normaliser of the attention and in learning from real tables with a hidden column.

*All formulas are checked numerically and all pictures are drawn by [idea.py](idea.py).*
