# Unsupervised digit discovery with k-means

**محمد ناصر رسن جري البهادلي** · CV-029 · Evening study · COM404 · L9  /  L12

A digit archive needs groups that a reviewer can name without providing labels during fitting. Does reducing 784 pixels to 50 features preserve cluster purity while reducing the time needed to fit ten clusters?

## Data and protocol

MNIST contains 60,000 training images of ten digits. A seed-42 permutation selects 10,000 distinct training rows. Grayscale values are divided by 255. Labels are used only for scoring this partition. No test images enter the analysis.

https://www.kaggle.com/datasets/hojjatk/mnist-dataset

شغّل سكربت التحميل. يجلب نسخة Keras من MNIST ويتحقق من SHA-256. نستخدم x_train وy_train فقط. ملف assignments.csv يحفظ أرقام الصفوف المختارة حتى تقدر ترجع لأي حالة.

## Run from a clean clone

Use 64-bit Python 3.12.  Run these commands in Windows PowerShell.

```powershell
git clone https://github.com/mohnr5025-ops/COM404-CV029-Mohammed-Nasser.git
cd COM404-CV029-Mohammed-Nasser
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe data/download_mnist.py
```

Once data preparation finishes, continue from the same directory.

```powershell
.venv\Scripts\python.exe src/check.py
.venv\Scripts\python.exe src/evaluate.py --quick
.venv\Scripts\python.exe src/evaluate.py
```

On macOS or Linux use python3.12 and .venv/bin/python. Use --data PATH with evaluate.py to point at an existing extracted dataset. On Windows, DEMO.cmd writes to demo_output. FULL.cmd runs the complete experiment and refreshes results. Rerunning can change timings. The PDF and this table document the supplied run and remain unchanged.

## Method

1. Flatten each 28 x 28 image. Save the original row index for every selected image.
2. Fit k-means++ on 784 pixels with k = 10, 20 starts and seed 42. Keep the smallest within-cluster sum of squares.
3. Fit randomized PCA with 50 components and the same seed. Repeat k-means with identical settings. Time PCA and fitting together.
4. Count labels in each cluster. Assign the most frequent label, then separately maximize one-to-one agreement with Hungarian assignment.
5. Project the compact centres back to pixels. Sweep k = 5 to 20 on PCA features with five starts except for the main k = 10 run.
6. Display 3,000 projected samples with t-SNE, perplexity 30 and seed 42. Colour indicates the fitted cluster, independent of the true label.

## Results

| Input | Majority | Purity | 1:1 acc. | Inertia | Seconds | Variance |
| --- | --- | --- | --- | --- | --- | --- |
| Raw | 0.5879 | 0.5879 | 0.5050 | 392,094 | 13.26 | 100.00% |
| PCA-50 | 0.5884 | 0.5884 | 0.5049 | 300,433 | 1.93 | 82.62% |

![Each tile shows the cluster ID, majority digit and within-cluster purity. The lower centres were reconstructed from 50 components.](results/cluster_centers.png)

PCA retained 82.62% of variance. Purity moved from 58.79% to 58.84%, a difference of five images. The timed fit fell from 13.26 to 1.93 seconds. Clusters 5 and 6 both favour zero, so one-to-one matching cannot assign both to zero. In cluster 8, 518 fours compete with 467 nines. Training image 57546 is a seven assigned to four. The elbow declines gradually around k = 10, consistent with multiple styles per digit.

This measures agreement on fitted data. To evaluate generalisation, freeze the PCA basis, centres and majority mapping before assigning unseen test images.

[elbow_plot](results/elbow_plot.png) · [tsne_clusters](results/tsne_clusters.png)

## Report and attribution

[Two-page PDF](report/report.pdf)

LeCun and Cortes, MNIST (CC BY-SA 3.0), via Keras. Software: scikit-learn, SciPy, NumPy and Pillow. Timing excludes plots, t-SNE and the k sweep.

[Keras MNIST mirror](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

The COM404 assignment and lecture roadmap informed the experiment. No third-party project source was imported. OpenAI ChatGPT (Codex) assisted with implementation, testing, analysis and report drafting. Review the scripts and reproduce the experiment before presenting.
