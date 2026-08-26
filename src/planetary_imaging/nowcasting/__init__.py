"""GOES-East nowcasting module.

Implements the DOP and DOP+ nowcasting model variants from arXiv:2608.20540
for short-range weather forecasting using GOES-East satellite imagery.

The model ingests 6 ABI (Advanced Baseline Imager) channels and produces
deterministic 0-6 hour forecasts at native resolution. Two variants are
supported:

- **DOP**: Uses 6 GOES ABI channels + 3 static geographic fields (9 input
  channels total) for a purely satellite-driven forecast.
- **DOP+**: Augments DOP inputs with 48 ERA5 reanalysis channels (57 input
  channels total) for improved skill, especially at longer lead times.

The encoder-decoder architecture downsamples by 32x and reconstructs the
forecast field at full resolution via skip connections.
"""
