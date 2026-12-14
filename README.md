# resnet-degredation-demo
A small replication of the degradation problem from Deep Residual Learning for Image Recognition (He et al., 2016) 

*Deep Residual Learning for Image Recognition* (He, Zhang, Ren & Sun, CVPR 2016):
**deeper plain networks train worse, and shortcut connections fix it.**

## The question

Adding layers to a neural network should never make it worse at fitting its training
data: a deeper network could simply copy a shallower one and leave its extra layers
doing nothing. Yet the paper found that deeper *plain* networks reach **higher training
error**. The authors call this the **degradation problem**.

Their fix is the **residual block**. Instead of learning a mapping H(x) directly, a
block learns the correction F(x) = H(x) − x and outputs

```
y = F(x) + x
```

The `+ x` is a *shortcut connection*. With all its weights at zero, the block passes
its input through unchanged, so "do nothing" becomes easy to learn.

This project tests that claim on a small problem that runs on a laptop CPU in minutes.

## Method

| | |
|---|---|
| **Data** | Two interlocking spirals: 1,000 points in 2-D, 2 classes, 2 turns per arm, small noise |
| **Plain block** | Linear → BatchNorm → ReLU (one layer) |
| **Residual block** | Linear → BatchNorm → ReLU → Linear → BatchNorm, then add the input and apply ReLU (two layers) |
| **Networks** | Input layer (2 → 64), a stack of blocks, output layer (64 → 2). Width 64 throughout |
| **Depths** | 2, 4, 8, 16, 32 and 64 hidden layers (a residual network of depth D has D/2 blocks) |
| **Fair comparison** | Plain and residual networks of the same depth have exactly the same number of parameters (e.g. 270,722 at depth 64): the shortcut adds none |
| **Training** | SGD, learning rate 0.05, momentum 0.9, batch size 128, 2,000 steps, identical for every network |
| **Repeats** | 3 random seeds per setting |
| **Measure** | Final **training** loss (cross-entropy) and training accuracy, as in the paper |

## Results

Mean over 3 seeds:

| Depth | Plain: training loss | Plain: training accuracy | Residual: training loss | Residual: training accuracy |
|---:|---:|---:|---:|---:|
| 2 | 0.001 | 100.0% | 0.002 | 100.0% |
| 4 | 0.001 | 100.0% | 0.001 | 100.0% |
| 8 | 0.003 | 100.0% | 0.001 | 100.0% |
| 16 | 0.012 | 99.8% | 0.001 | 100.0% |
| 32 | 0.020 | 100.0% | 0.001 | 100.0% |
| **64** | **0.683** | **53.9%** | **0.012** | **99.7%** |

- **Degradation:** plain networks fit worse as they get deeper. At 64 layers they fail
  completely: a loss of about 0.69 and accuracy near 50% are what guessing gives.
- **The fix:** residual networks of the same size keep fitting the data almost
  perfectly at every depth.
- **Spread:** one of the three 64-layer residual runs ended with a higher loss (0.034)
  than the others, though it still reached 99.1% accuracy. The error bars in the chart
  show the range across seeds.

Training loss over time for a shallow (4-layer) and a deep (64-layer) network of each type:

![Training curves](figures/training_curves.png)

What the 64-layer networks actually learned. The plain network's prediction is a
smear; the residual network traces the spirals:

![Decision boundaries](figures/decision_boundaries.png)

## How to run it

Requires Python 3.10 or newer. No GPU needed.

```bash
git clone https://github.com/YOUR-USERNAME/resnet-degradation-demo.git
cd resnet-degradation-demo
pip install -r requirements.txt
```

Then open `demo.ipynb` (in VS Code or Jupyter) and choose **Run All**. The whole notebook
takes about 5–10 minutes on a laptop CPU. All random seeds are fixed, so results should
match the table above closely.

All settings (depths, width, steps, seeds) are in the notebook's settings cell.

## Project structure

```
├── demo.ipynb          the full experiment
├── requirements.txt    Python packages needed
├── results/            raw results as CSV files
│   ├── training_curves.csv
│   ├── depth_sweep.csv       every run (type, depth, seed, loss, accuracy)
│   └── depth_summary.csv     mean and range over seeds
└── figures/            the charts shown above
```

## Limitations

- This is a **toy illustration** of the paper's idea, not a reproduction of its
  ImageNet results: 2-D data, small fully connected networks instead of convolutional
  ones, and a fixed training budget.
- It measures **training** loss and accuracy only, which is what degradation is about.
  It does not test how well the networks handle new data.
- Three seeds per setting show the pattern is consistent, but not how often it would
  fail across many more runs.

## Next steps

- Add a held-out test set to measure accuracy on new points.
- Repeat the experiment with convolutional networks on CIFAR-10, following Section 4.2
  of the paper.
- Run more seeds and longer training to see whether the deep plain networks ever recover.

## Reference

K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.*
Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR),
2016, pp. 770–778.

## About

Built by Kayleigh Griffin as part of a poster presentation for Math 456