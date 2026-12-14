# Data Governance and KVKK Rules (fictional bank)

## Consent for marketing
Under KVKK (Turkish Personal Data Protection Law) customer data may only be used for marketing campaigns if the customer has given explicit consent (açık rıza). Retention campaigns check the consent flag before any message is sent. Customers without consent may only receive service notifications.

## Data minimisation
Analytics environments use pseudonymised customer identifiers. Names, national ID numbers and phone numbers never enter the analytics warehouse.

## Retention periods
Transaction records are retained for 10 years in line with banking regulation. Model training snapshots are kept for 5 years so that any model decision can be reproduced for audit.

## Access control
Gold tables are readable by analysts. Bronze and landing zones are restricted to data engineering. LLM assistants only get read-only access to the gold schema.

## Data quality ownership
Each source table has an owner. Failed hard quality checks stop the pipeline and notify the data owner; soft check failures are logged and the affected rows are quarantined or fixed.
