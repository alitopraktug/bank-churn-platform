-- Silver: cleaned, typed, business-friendly customer master
select
    customer_id::bigint                         as customer_id,
    2026 - birth_year                           as age,
    city,
    segment,
    tenure_months::int                          as tenure_months,
    n_products::int                             as n_products,
    has_salary_account::boolean                 as has_salary_account,
    monthly_income_try::double                  as monthly_income_try,
    complaints_last_6m::int                     as complaints_last_6m
from {{ source('bronze', 'customers') }}
