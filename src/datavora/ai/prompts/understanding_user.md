## User Analysis Goal
{user_prompt}

## Dataset Profile Summary (Schema, Stats, up to 5 Sample Rows)
```json
{dataset_summary}
```

Analyze the dataset profile above and return the structured understanding JSON:
- `business_domain`
- `business_summary`
- `column_descriptions`
- `suggested_kpis` (each with `name`, `formula` in plain words, `required_columns`, `grain`)
- `recommended_dimensions`
- `recommended_date_column`
- `data_quality_warnings`
- `clarifying_questions`

