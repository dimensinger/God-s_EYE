# Red vs Orange Color Separation

**96.63% accuracy — 178 samples, 9 video sources.**

## Method

**a*−b* 主判据 + L* 退化**

| Zone | a*−b* range | Rule |
|------|------------|------|
| Red (confident) | > 4.5 | → Red |
| Orange (confident) | < -3.5 | → Orange |
| Ambiguous | [-3.5, 4.5] | L* < 39 → Red (深红), else → Orange |

Normal Red has a*−b* ≈ +10~+15. Deep/dark red stickers lose saturation
in Lab space, pushing a*−b* toward zero and into the ambiguous zone.
L* disambiguates: deep reds are dark (L* < 39), oranges are bright.

## Results (fixed parameters, full dataset)

| Version | Accuracy | Red | Orange | R→O | O→R |
|---------|----------|-----|--------|-----|-----|
| v1 a*−b* only | 95.51% | 97.6% | 93.7% | 2 | 6 |
| **v2 + L\* fallback** | **96.63%** | **98.8%** | **94.7%** | **1** | **5** |

Remaining 6 errors are physically ambiguous in Lab space (across both
a*−b* and hue), concentrated in 4 videos with unusual lighting/stickers.

## Usage

```python
from classifier import RedOrangeClassifier
clf = RedOrangeClassifier()
r = clf.classify([B, G, R])
# {"label": "R"|"O", "confidence": 0~1, "fallback": bool}
```

`fallback=True` means the pixel was in the ambiguous zone — the caller
may want to use geometric context for additional verification.
