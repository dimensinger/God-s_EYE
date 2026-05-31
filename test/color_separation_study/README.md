# Red vs Orange Color Separation

**96.05% LOOCV accuracy** on 178 samples (83R + 95O) from 9 video sources.

## Method

**Best feature: `a* − b*` (CIELAB green-red minus blue-yellow axis)**

Red: a* > b* (a*−b* ≈ +10~+15)
Orange: a* < b* (a*−b* ≈ -20~-25)

Single scalar threshold at **2.0**:
- a*−b* > 2.0 → Red
- a*−b* < 2.0 → Orange

## Comparison of All Spaces

| Space | Best Dim | LOOCV Acc | Notes |
|-------|----------|-----------|-------|
| **`a* − b*`** | — | **96.05%** | winner |
| LCh hue (h°) | h | 95.48% | close second |
| a*/b* ratio | — | 95.48% | degenerate near b*=0 |
| norm-rgb g | g | 93.79% | less robust to lighting |
| LCh 3D | mahal | 93.82% | overkill |
| std Lab 3D | mahal | 92.70% | current pipeline baseline |
| std Lab a* | a* | 88.14% | red-green axis alone |
| HSV hue | H | 87.57% | RGB-derived hue inferior |

## Classifier

```python
from classifier import RedOrangeClassifier
clf = RedOrangeClassifier()
result = clf.classify([B, G, R])  # {"label": "R"|"O", "confidence": 0.5~1.0}
```

Only depends on numpy + cv2. `confidence` ramps from 0.5 at threshold to 1.0 at ±5 margin.
