# Report outline

Write each section in its own file in this folder (e.g. `01_description.md`), then
combine them at the end. Charts go in `report/figures/`. Every bullet below is a
grading requirement from the assignment; tick it off once it's covered.

Grading: Report 70% (requirements 60% + overall quality 10%) · Code 20% · Web hosting 5% · GitHub 5%

## 1. Description of the Project (5%): Person B
- [ ] State the project's objectives
- [ ] Explain why the problem is meaningful and worth studying
- [ ] Describe why understanding political polarization at the county level matters

## 3. Data Collection (10%): Person A
*(The assignment has no section 2.)*
- [ ] Justify the datasets used (MIT election returns, USDA county data, rural-urban codes)
- [ ] Describe how the data was collected (sources, links, download dates)
- [ ] Report the amount of data and its metadata (rows, columns, years, counties)
- [ ] Show representative sample rows

## 4. Data Processing and Feature Engineering (10%): Person B
- [ ] Describe the preprocessing steps (FIPS cleanup, pivoting, dropped states, missing values, merge)
- [ ] Describe the feature engineering methods
- [ ] Justify each selected feature (table: feature, source, why it's included)

## 5. Model Development (10%): Person A
- [ ] Describe the model input (features) and output (abs_margin, landslide)
- [ ] Describe the algorithms (baselines + tree models)
- [ ] Present the evaluation metrics and test results (`models/metrics.csv`)
- [ ] Discuss model performance

## 6. Polarization Analysis and Discussion (10%): shared
Person A:
- [ ] Define how polarization is represented or measured (abs_margin, landslide > 20 points)
- [ ] Discuss factors that appear to contribute to polarization
- [ ] Identify the most important features according to the model (`models/feature_importance.csv`)
- [ ] Discuss whether the relationships are intuitive or surprising

Person B:
- [ ] Discuss potential biases in the dataset
- [ ] Explain the limitations of using ML to understand polarization
- [ ] Discuss the difference between correlation and causation
- [ ] Discuss possible ethical concerns or unintended consequences

## 7. Showcase (5%): Person B
- [ ] Show how the trained model is used inside the app
- [ ] Present the final app in action (screenshots + link)

## 8. Discussion and Conclusions (5%): Person A
- [ ] Summarize the major findings
- [ ] Discuss project challenges
- [ ] Explain how course concepts were applied
- [ ] Suggest future improvements

## Other deliverables
- [ ] Demo video, 1–2 minutes (Person B)
- [ ] App hosted and working at a public link (Person B)
- [ ] Code commented and readable (both)
- [ ] GitHub repo public, checked from a logged-out browser before submitting (both)
