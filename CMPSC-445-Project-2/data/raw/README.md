# Raw data

Put the downloaded files here under **exactly** these names; the scripts look for them.
Never edit these files. All cleaning happens in `src/`.

Shortcut: `python -m src.download_data` fetches every file with a direct link.
The MIT file has to be downloaded by hand.

| Save as | Owner | What it is | Download |
| --- | --- | --- | --- |
| `countypres_2000-2024.csv` | A | MIT County Presidential Election Returns 2000–2024 | [Dataverse page](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/VOQCHQ): click `countypres_2000-2024.tab` → Access File → *Comma Separated Values (Original File Format)*, fill in the short form |
| `County Presidential Returns 2000-2024.md` | A | Codebook for the MIT file (column meanings) | Same page |
| `education.csv` | B | USDA educational attainment, 1970–2023 | [CSV](https://www.ers.usda.gov/media/5495/educational-attainment-for-adults-age-25-and-older-for-the-united-states-states-and-counties-1970-2023.csv?v=77166) |
| `unemployment_income.csv` | B | USDA unemployment and median household income, 2000–23 | [CSV](https://www.ers.usda.gov/media/5497/unemployment-and-median-household-income-for-the-united-states-states-and-counties-2000-23.csv?v=87214) |
| `poverty.csv` | B | USDA poverty estimates, 2023 | [CSV](https://www.ers.usda.gov/media/5496/poverty-estimates-for-the-united-states-states-and-counties-2023.csv?v=11300) |
| `population.csv` | B | USDA population estimates, 2020–23 | [CSV](https://www.ers.usda.gov/media/5499/population-estimates-for-the-united-states-states-and-counties-2020-23.csv?v=55815) |
| `rucc_2023.csv` | B | USDA Rural-Urban Continuum Codes 2023 (1 = most urban, 9 = most rural) | [CSV](https://ers.usda.gov/media/5768/2023-rural-urban-continuum-codes.csv?v=67081) |
| `geojson-counties-fips.json` | B | County shapes for the app's map | [JSON](https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json) |

Source pages (cite these in report section 3):
[USDA County-level Data Sets](https://www.ers.usda.gov/data-products/county-level-data-sets/county-level-data-sets-download-data) ·
[USDA Rural-Urban Continuum Codes](https://ers.usda.gov/data-products/rural-urban-continuum-codes) ·
[MIT Election Data and Science Lab](https://electionlab.mit.edu/data)
