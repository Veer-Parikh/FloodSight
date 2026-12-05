# Why my flood model failed on a new country

In Spain, my single-date model predicted 2.377 km² of floodwater against 0.167 km² in the reference, within the sampled footprint. Its flood IoU was just 0.048. In Bolivia, the same training recipe achieved 0.845 on a held-out event. That difference was the reason to evaluate complete held-out flood events. A single pooled score would have hidden the Spain result. [Phase 3 event metrics and area](../../reports/phase3-results.md)

## What the model could see

The fused U-Net received Sentinel-1 radar and Sentinel-2 optical imagery. A smooth water surface often appears dark to radar because it reflects much of the signal away from the sensor. Radar shadow can appear dark too. Buildings can increase the return through double bounce, and narrow rivers can be difficult to resolve. Optical water indices can be excellent when the scene is visible. On shared evaluated pixels, a simple NDWI threshold achieved 0.815 surface-water IoU, compared with 0.743 for fusion. The threshold marks water of either type. Distinguishing a standing river from new inundation takes additional evidence. [Matched baseline experiment](../../reports/roadmap-benchmark.md) · [ESA flood-extent guidance](https://knowledge-hub-gda.esa.int/eo_capability/flood-extent/)

Clouds can block the reflected light optical sensors measure. Sentinel-1 sends microwave pulses and can measure surface backscatter through clouds. I tested the model’s reliance on optical input by replacing each optical band with its training mean. The fused model’s flood IoU fell from 0.505 to 0.323, while the radar-only U-Net held at 0.291. In the gallery I could see features consistent with cloud and shadow. I would need independently labeled cloud, terrain and urban conditions to measure errors attributable to each. [Copernicus Sentinel-1 documentation](https://documentation.dataspace.copernicus.eu/Data/SentinelMissions/Sentinel1.html) · [Gallery and error review](../../reports/phase3-results.md#error-review-and-area)

## What helped

I added what was missing from a single image: evidence of how the site looked earlier. FloodSight aligns the observed radar with two or more independently dated pre-event radar observations, then uses the earlier median and the change from it. Its review raster shows where that information added or removed a flood call and reports the area of each change in km².

On 31 separate evaluation chips, the radar-history models reached 81.9% precision and 74.2% recall, versus 60.5% and 73.3% for the original U-Net on the same pixels. Several events remained weak, including missed floods in Somalia. Choosing the model from the paired result gave me a measurable improvement and a clearer explanation of what the pipeline still struggles with. [Radar-history evaluation and per-event results](../../reports/precision-results.md)
