-- Gold: customer dimension (star schema)
select
    customer_id, age, city, segment, tenure_months, n_products,
    has_salary_account, monthly_income_try, complaints_last_6m,
    case when age < 30 then '18-29' when age < 45 then '30-44'
         when age < 60 then '45-59' else '60+' end as age_band
from {{ ref('stg_customers') }}
