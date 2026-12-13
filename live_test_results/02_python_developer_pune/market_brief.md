# Talent Market Scout — Final Market Brief

## Executive Summary
The analyzed sample consists of 1 unique worldwide remote posting from Databento with full compensation transparency. Key skills identified include Python, APIs, C++, and Rust. Due to the limited sample size of 1 posting, broader market demand must be interpreted cautiously.

## Hiring Outlook: **Competitive**
The sample size is restricted to a single worldwide remote posting, requiring broader sourcing to accurately gauge local market competitiveness.

## Key Insights
1. **Observed sample demand consists of a single worldwide remote posting.** (Confidence: `Low`, Supporting postings: `1`, Source: `demand`)
   - Evidence: Total analyzed unique postings equal 1, categorized under worldwide remote geographic breakdown.
2. **Compensation is fully disclosed for the analyzed posting, offering an annual salary range.** (Confidence: `High`, Supporting postings: `1`, Source: `compensation`)
   - Evidence: Salary disclosure percentage is 100.0 with a median salary of 117500.0 USD.
3. **Python is identified as a core required skill in the analyzed posting.** (Confidence: `High`, Supporting postings: `1`, Source: `skills`)
   - Evidence: Python appears in the top skills list with 100.0 percentage occurrence.

## Recommendations
- **Suggested Job Title**: Python Developer
- **Salary Band**: USD 117,500 (annual, middle 50%)
- **Top Skills**: Python, APIs, C++, Rust

## Run Notes
- **Original Request**: Find Python Developer jobs in Pune, India.
- **Postings Analysed**: 1
- **Source-wise Posting Counts**: jobicy: 1
- **Geographic Breakdown**: Worldwide remote opportunities: 1
- **Provider Coverage**:
  - youth4work: raw=0, relevant=0, unique=0, retained=0, failures=0
  - arbeitnow: raw=0, relevant=0, unique=0, retained=0, failures=0
  - jobicy: raw=1, relevant=1, unique=1, retained=1, failures=0
- **Assumptions**:
  - All volume, compensation, and skill metrics are computed deterministically over deduplicated postings.
  - Observed posting counts and employer concentration reflect only the retrieved sample, not total market-wide demand.
  - Salary disclosure percentages reflect only the retrieved sample, not market-wide salary transparency.
  - Compensation statistics reflect annual USD postings only.
- **Limitations**:
  - Skipped provider 'arbeitnow': Arbeitnow covers Europe/UK/international remote roles and lacks Indian local coverage.
  - Skipped provider 'jobicy': Jobicy provides remote-only listings and is reserved for remote searches/fallback.
  - Expanded role search from 'Python Developer' to meaningful variants (Python Software Engineer, Back End Python Developer) in 'Pune, India'.
  - Expanded Round 2 to geographically filtered remote listings for 'Pune, India'.
  - Unconfigured provider 'adzuna': ADZUNA_APP_ID / ADZUNA_APP_KEY not configured in environment.
  - Unconfigured provider 'jooble': JOOBLE_API_KEY not configured in environment.
  - Small sample size (1 < 5 threshold): hiring outlook is directional only.