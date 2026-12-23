# Source

Jay R. Ritter, University of Florida, "Initial Public Offerings: Underpricing",
https://site.warrington.ufl.edu/ritter/files/IPOs-Underpricing.pdf (read 2026-12-22).

- `ipo_year_averages.csv`: Table 1, number of IPOs and mean first-day return by year, 1980-2026.
- `ipo_price_range_by_year.csv`: Table 6, share priced below, within and above the original range.
- `first_day_return_by_range_position.csv`: Table 7, mean first-day return by position, by era.

Checks run on the extraction: Table 1 rows sum to 9,434 deals with a weighted
mean of 19.0%, and Table 6 rows give 21.5% with 26.7 / 47.3 / 26.0% below,
within and above, all as published (Table 6 counts sum to 6,909 against a
published 6,908). Table 7 averages times Table 6 shares reproduce each era's
mean to within 0.3 points.

Ritter measures position against the ORIGINAL range. This project's deals use
the last range before pricing, so a deal whose range was raised first counts
as "within" here more often than it would in his data.
