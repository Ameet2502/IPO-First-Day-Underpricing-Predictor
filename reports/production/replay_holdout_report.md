# Monitoring report (replay (not live, logs untouched))

Model `gp6-v1-864fa0db-20261223T134817Z`, generated 2026-12-23T13:48:20+00:00.

- scored deals: 20
- R2 vs training mean: +0.289
- Spearman rho: +0.80
- one-sided p: 0.0000
- MAE model: 0.255
- MAE benchmark: 0.360
- 90% interval coverage (window): 90%
- out-of-domain share (window): 15%
- caution or worse (window): 35%
- PSI by feature, window vs training (permutation p): log_gross_proceeds 4.46 (p 0.001), is_tech 0.00 (p 1.000), vc_backed 0.07 (p 0.552), share_overhang 1.24 (p 0.047), vix_level 0.52 (p 0.155), price_revision_pct 0.41 (p 0.251)

**Triggers:** input drift on log_gross_proceeds: PSI 4.46 above 0.25 (permutation p 0.001); input drift on share_overhang: PSI 1.24 above 0.25 (permutation p 0.047)

**Watch:** none

Recommended status: REVIEW
