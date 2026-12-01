"""princeton_noise: predicting urban noise levels from the built environment.

Modules
-------
config        Paths and constants shared by every step.
io            Readers for the noise measurements and the external GIS layers.
traffic       Traffic volume assignment and the physically based Traffic Index.
features      Environmental feature engineering around each measurement site.
splits        Random and geographic (spatial) train/test splitting schemes.
models        Mean baseline, Traffic-Index regression, Ridge and variants.
metrics       Skill score, RMSE, region bootstrap and permutation tests.
evaluation    Cross-validation driver that ties splits, models and metrics.
diagnostics   Semivariogram / noise ceiling, session effects, coefficient stability.
plotting      Shared plotting style, basemap helper and PNG+SVG saving.
"""
__version__ = "1.0.0"
