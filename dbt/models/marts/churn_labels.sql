-- Gold: label = no transactions at all in the 3 months after the cutoff
{% set cutoff = var('cutoff_date') %}
{% set label_end = var('label_end_date') %}
select
    c.customer_id,
    case when count(t.tx_id) = 0 then 1 else 0 end as churned
from {{ ref('dim_customer') }} c
left join {{ ref('stg_transactions') }} t
  on t.customer_id = c.customer_id
 and t.tx_date >= date '{{ cutoff }}'
 and t.tx_date <  date '{{ label_end }}'
group by 1
