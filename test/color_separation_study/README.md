# Red vs Orange Color Separation

**95.5% accuracy — Lab 空间线性分类天花板.**

178 samples (83R + 95O), 9 video sources, LOOCV validated.

## Result

| Metric | Value |
|--------|-------|
| Method | CIELAB a*−b* scalar threshold at 2.0 |
| Overall | 95.5% (170/178) |
| Red | 97.6% (81/83) |
| Orange | 93.7% (89/95) |
| Errors | 2 R→O, 6 O→R |

## Why 95.5% is the ceiling

All 6 Orange→Red errors have **both** a*−b* > 2 AND LCh hue < 43° — they
are genuinely red-appearing in every Lab-derived color space. Adding a second
dimension (L*, C*, hue, a*/b*), 2D Mahalanobis, or Fisher LDA does not
improve the result. These samples are physically ambiguous: orange stickers
under certain lighting, or inherently reddish-orange pigment.

## Multi-space comparison

| Space | Best Feature | Accuracy |
|-------|-------------|----------|
| **a*−b*** | — | **95.5%** |
| LCh hue | h° | 95.5% |
| norm-rgb g | g | 93.8% |
| LCh 3D | mahal | 93.8% |
| Lab 3D | mahal | 92.7% |
| HSV hue | H | 87.6% |

a*−b* is recommended because it's simpler and more interpretable than hue.

## Usage

```python
from classifier import RedOrangeClassifier
clf = RedOrangeClassifier()
r = clf.classify([B, G, R])
# {"label": "R"|"O", "confidence": 0.5~1.0, "ab_diff": float}
```

`confidence < 0.6` means near the decision boundary — caller should use
geometric constraints (e.g. which face the pixel belongs to) as fallback.

## Files

| File | Purpose |
|------|---------|
| `classifier.py` | Final classifier, import-ready |
| `study_red_orange.py` | Round 1: exhaustive space search |
| `study_round2.py` | Round 2: error analysis, LDA, ceiling test |
| `outputs/report.json` | Quantitative metrics for all spaces |
| `outputs/` | Scatter plots, histograms |
