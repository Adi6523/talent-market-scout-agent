# Talent Market Scout — Final Market Brief

## Executive Summary
The analyzed sample indicates a modest volume of 3 unique remote-eligible postings originating from country-remote sources. Compensation data is available with disclosed salaries ranging between 150000.0 USD and 230000.0 USD annually. Top technical skill requirements prominently feature Artificial Intelligence and TypeScript across all reviewed opportunities.

## Hiring Outlook: **Competitive** (`insufficient_evidence`)
The sample size is limited to 3 postings, reflecting specific remote opportunities with clear compensation and specialized skill demands such as Artificial Intelligence and TypeScript.

## Key Insights
1. **Sample demand consists entirely of country-remote postings with 3 unique opportunities identified.** (Confidence: `Medium`, Supporting postings: `3`, Source: `demand`)
   - Evidence: Geographic breakdown shows 3 postings categorized under country_remote.
2. **Salary disclosure is present in a portion of the remote postings, providing an annual range.** (Confidence: `High`, Supporting postings: `2`, Source: `compensation`)
   - Evidence: Compensation analytics show 2 postings with salary out of 3 total analyzed postings, disclosing a minimum salary of 150000.0 USD and maximum salary of 230000.0 USD.
3. **Artificial Intelligence and TypeScript are universally required across all analyzed postings in the sample.** (Confidence: `High`, Supporting postings: `3`, Source: `skills`)
   - Evidence: Skill analysis indicates Artificial Intelligence and TypeScript both appear in 3 postings with a 100.0 percentage.

## Recommendations
- **Suggested Job Title**: Software Engineer
- **Salary Band**: Unavailable (insufficient salary data)
- **Top Skills**: Artificial Intelligence, TypeScript, React, API, AWS, Backend Development, Claude, Cursor, Excel, Firmware, Git, Go, GraphQL, JavaScript, LangGraph

## Run Notes
- **Original Request**: Find Engineer jobs in Texas.
- **Postings Analysed**: 3
- **Source-wise Posting Counts**: jobicy: 3
- **Geographic Breakdown**: Country-eligible remote opportunities: 3
- **Provider Coverage**:
  - arbeitnow: raw=0, relevant=0, unique=0, retained=0, failures=0
  - jobicy: raw=23, relevant=3, unique=3, retained=3, failures=0
- **Search Outcome Breakdown**: raw=23, excluded=20, duplicates=0, retained=3
- **Skipped Providers**:
  - adzuna: ADZUNA_APP_ID / ADZUNA_APP_KEY not configured in environment.
  - jooble: JOOBLE_API_KEY not configured in environment.
  - youth4work: Youth4work only covers Indian jobs and does not support US geographic searches.
  - arbeitnow: Arbeitnow primarily covers Europe/UK/international remote roles with limited US local coverage.
  - jobicy: Jobicy provides remote-only listings and is reserved for remote searches/fallback.
- **Excluded Postings (Rejection Reasons)**:
  - [jobicy] Senior Engineering Manager, Consumer / New Verticals: Role mismatch: 'Senior Engineering Manager, Consumer / New Verticals' does not match target role 'Software Engineer'.
  - [jobicy] Customer Success Engineer: Role mismatch: 'Customer Success Engineer' does not match target role 'Software Engineer'.
  - [jobicy] Engineering Manager - MLOps & Analytics: Role mismatch: 'Engineering Manager - MLOps & Analytics' does not match target role 'Software Engineer'.
  - [jobicy] Engineering Manager - App Stores: Role mismatch: 'Engineering Manager - App Stores' does not match target role 'Software Engineer'.
  - [jobicy] Embedded & Desktop Linux Systems Engineer - Optimisation: Role mismatch: 'Embedded & Desktop Linux Systems Engineer - Optimisation' does not match target role 'Software Engineer'.
  - [jobicy] Linux Cryptography and Security Engineer: Role mismatch: 'Linux Cryptography and Security Engineer' does not match target role 'Software Engineer'.
  - [jobicy] Junior Ubuntu Software Engineer: Geographic eligibility mismatch: 'EMEA,  LATAM,  Canada,  USA' does not cover 'Austin, TX'.
  - [jobicy] Applications Engineering Manager (West Coast): Role mismatch: 'Applications Engineering Manager (West Coast)' does not match target role 'Software Engineer'.
  - [jobicy] Senior Applications Engineer (West Coast): Role mismatch: 'Senior Applications Engineer (West Coast)' does not match target role 'Software Engineer'.
  - [jobicy] Lead DevOps Engineer: Role mismatch: 'Lead DevOps Engineer' does not match target role 'Software Engineer'.
- **Assumptions**:
  - All volume, compensation, and skill metrics are computed deterministically over deduplicated postings.
  - Observed posting counts and employer concentration reflect only the retrieved sample, not total market-wide demand.
  - Salary disclosure percentages reflect only the retrieved sample, not market-wide salary transparency.
  - Compensation statistics reflect annual USD postings only.
- **Limitations**:
  - Skipped provider 'youth4work': Youth4work only covers Indian jobs and does not support US geographic searches.
  - Skipped provider 'arbeitnow': Arbeitnow primarily covers Europe/UK/international remote roles with limited US local coverage.
  - Skipped provider 'jobicy': Jobicy provides remote-only listings and is reserved for remote searches/fallback.
  - Expanded Round 2 to geographically filtered remote listings for 'Austin, TX'.
  - Unconfigured provider 'adzuna': ADZUNA_APP_ID / ADZUNA_APP_KEY not configured in environment.
  - Unconfigured provider 'jooble': JOOBLE_API_KEY not configured in environment.
  - Small sample size (3 < 10 threshold): hiring outlook is directional only.