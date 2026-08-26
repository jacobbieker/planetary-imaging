"""C3DIR: Cloud 3-Dimensional Imager Retrieval.

Deep learning model for retrieving vertically-resolved 3D cloud properties
from passive satellite imagers, trained against EarthCARE ACM-CAP retrievals.
Based on White et al. (2026) arXiv:2607.16929.

Retrieves 80-level vertical profiles (0-20km, 0.25km spacing) of:
- Hydrometeor masks (any, ice, liquid, rain)
- Water content (IWC, LWC, RWC)
- Effective radii (ice, liquid)
"""
